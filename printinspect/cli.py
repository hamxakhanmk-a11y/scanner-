"""Milestone 1 CLI: one reference PDF + one single-up scan -> heatmap + flagged regions.

Exit codes: 0 = pass (no regions), 1 = fail (regions flagged), 2 = error.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .align import AlignmentError, align
from .diff import DiffParams, detect
from .imageio import dieline_mask, imread, imwrite, load_any, photo_mask, save_rgb
from .metrics import RunMetrics
from .photo import flatten_illumination, substrate_mask
from .report import render_heatmap, save_preview, save_region_crops, save_sheet_overview, write_json
from .text import RefRenderer, TextParams, blocks_from_design, check_sheet, check_text, extra_print, extract_words
from .ups import Up, carton_mask, crop_up, find_ups, straighten, survey, uncovered_print

log = logging.getLogger("printinspect")

# Presets fill in any setting the user didn't pass explicitly.
PHOTO_DEFAULTS = {"tolerance": 10, "blur": 3.0, "min_area": 150, "group": 20}
# PDF vs PDF: no scanner tone curve, paper texture or misregistration, so compare colours
# as-is and tighten tolerances (colour changes become real differences).
# Printed sheet vs PDF on a flatbed/feed scanner. Tuned on a real 36" sheet (Esomega, Contex
# SD One MF): feed stretch and plate registration leave 2-5 px offsets (removed by per-tile
# local alignment, which is on by default here), and PDF colours (spot vs process) never
# match print exactly, so only strong differences (ΔE > 30) count as content errors.
# Tolerance stays at 2 px so swapped letters / changed digits in small text are still caught.
# Colour drift is a separate check against the approved OK sheet.
# Measured on a real 300 DPI sheet with planted faults: at 0.7 every erased character and decimal
# point on all ups was caught, with fewer false alarms than 0.4 (below that real scans are noise).
SHEET_TEXT_MASS = 1.0
BLOCK_SEARCH_PX = 36  # how far (px at 300 DPI, ~3 mm) a text block is searched for around its design position
WIDE_SEARCH_PX = 142  # ~12 mm: how far a section may sit when the design file is laid out unlike the plates
SCANNER_DEFAULTS = {"tolerance": 2, "threshold": 30.0}
DIGITAL_DEFAULTS = {"tolerance": 1, "blur": 0.7, "threshold": 4.0}
STANDARD_DPI = (150, 200, 240, 300, 400, 600, 800, 1200)
MIN_UP_SCORE = 0.45  # match with the design from which an up counts when deciding by itself that a scan is a sheet
_FLAGS = {"threshold": "--threshold", "tolerance": "--tolerance", "blur": "--blur", "min_area": "--min-area", "group": "--group"}


def build_parser() -> argparse.ArgumentParser:
    d = DiffParams()
    p = argparse.ArgumentParser(prog="printinspect", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", type=Path,
                   help="client-approved PDF, or an image of an approved print (golden sample)")
    p.add_argument("scan", type=Path, help="sheet to check: scan/photo (TIFF/PNG/JPEG/HEIC) or a PDF")
    p.add_argument("-o", "--out", type=Path, default=None,
                   help="output directory (default: ./runs/<scan-name>-<timestamp>)")
    p.add_argument("--page", type=int, default=0, help="reference PDF page index (0-based)")
    p.add_argument("--scan-page", type=int, default=0, help="page index (0-based) when the sheet to check is a PDF")
    p.add_argument("--dpi", type=int, default=300, help="rasterization DPI; match the scan")
    p.add_argument("--threshold", type=float, default=d.threshold_de, help="ΔE flag threshold")
    p.add_argument("--min-area", type=int, default=d.min_area_px, help="min flagged blob area, px")
    p.add_argument("--tolerance", type=int, default=d.tolerance_px, help="misregistration tolerance, px")
    p.add_argument("--blur", type=float, default=d.blur_sigma, help="Gaussian sigma, px (0 = off)")
    p.add_argument("--group", type=int, default=d.group_px, help="merge blobs within this many px")
    p.add_argument("--border", type=int, default=d.border_px, help="ignore this many px at scan edges")
    p.add_argument("--ignore-mask", type=Path, default=None,
                   help="PNG in reference frame; white = ignore (foil, UV, varnish)")
    p.add_argument("--no-ecc", action="store_true", help="skip ECC fine alignment")
    p.add_argument("--no-local-align", action="store_true", help="scanner mode: skip per-tile local alignment")
    p.add_argument("--local-align", action="store_true",
                   help="per-tile local alignment (board not flat, paper stretch, lens distortion)")
    p.add_argument("--substrate-mask", action="store_true",
                   help="ignore everything outside the printed board (background around the die-cut)")
    p.add_argument("--flatten", action="store_true", help="correct uneven lighting")
    p.add_argument("--digital", action="store_true",
                   help="PDF vs PDF comparison (automatic when both inputs are PDFs): exact colours, "
                        "tight tolerances (threshold 4, tolerance 1, blur 0.7)")
    p.add_argument("--photo", action="store_true",
                   help="handheld phone photo: implies --local-align --substrate-mask --flatten and "
                        "wider defaults (tolerance 10, blur 3, min-area 150, group 20)")
    p.add_argument("--sheet", action="store_true",
                   help="treat the scan as a full sheet even if only one up is found (default: decided by "
                        "itself; every up that is found is checked)")
    p.add_argument("--single", action="store_true", help="the scan is one up: don't look for others")
    p.add_argument("--ups", type=int, default=None,
                   help="how many ups the sheet should have (a different count fails the sheet)")
    p.add_argument("--expected", type=Path, default=None,
                   help="JSON list of areas (x_mm, y_mm, w_mm, h_mm on the design page) where a difference is "
                        "intended: they are not checked, and are listed in the result")
    p.add_argument("--up-mass", type=float, default=1.0,
                   help="sheet mode: ink difference between one up and the others that is flagged, px² at 300 DPI")
    p.add_argument("--no-text", action="store_true", help="skip the character-level text check")
    p.add_argument("--text-mass", type=float, default=None,
                   help="text check: min ink difference to flag, px² at 300 DPI (lower = more sensitive); "
                        f"default {TextParams.min_mass}, on a sheet checked against its combined print {SHEET_TEXT_MASS}")
    p.add_argument("--text-excess", type=float, default=TextParams.min_excess,
                   help="text check: per-pixel ink-coverage noise floor, 0..1")
    p.add_argument("--text-tol", type=float, default=TextParams.tolerance_px,
                   help="text check: allowed residual edge shift after word re-registration, px")
    p.add_argument("--save-aligned", action="store_true", help="also write the aligned scan + reference")
    p.add_argument("--save-crops", action="store_true",
                   help="write crops/region_<id>.jpg (reference | scan) for each flagged region")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _setup_logging(out_dir: Path, verbose: bool) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    for h in list(root.handlers):  # repeated runs in one process (tests)
        root.removeHandler(h)
        h.close()
    for h in (logging.StreamHandler(sys.stderr), logging.FileHandler(out_dir / "run.log", encoding="utf-8")):
        h.setFormatter(fmt)
        root.addHandler(h)


def run(args: argparse.Namespace, argv_override: list[str] | None = None) -> int:
    out_dir: Path = args.out or Path("runs") / f"{args.scan.stem}-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(out_dir, args.verbose)
    log.info("printinspect %s  ref=%s  scan=%s  out=%s", __version__, args.reference, args.scan, out_dir)

    argv = sys.argv[1:] if argv_override is None else argv_override
    given = {a.split("=", 1)[0] for a in argv}

    def apply_preset(preset: dict) -> None:
        for attr, val in preset.items():
            if _FLAGS[attr] not in given:
                setattr(args, attr, val)

    is_pdf = lambda p: p.suffix.lower() == ".pdf"  # noqa: E731
    digital = args.digital or (is_pdf(args.reference) and is_pdf(args.scan) and not args.photo)
    if args.photo:
        args.local_align = args.substrate_mask = args.flatten = True
        # Handheld photos: board not flat + lens + softer focus leave ~5-12 px local
        # misregistration, so widen tolerances unless the user set them explicitly.
        apply_preset(PHOTO_DEFAULTS)
    elif digital:
        apply_preset(DIGITAL_DEFAULTS)
    else:
        apply_preset(SCANNER_DEFAULTS)
        if not args.no_local_align:
            args.local_align = True
    params = DiffParams(blur_sigma=args.blur, tolerance_px=args.tolerance, threshold_de=args.threshold,
                        min_area_px=args.min_area, border_px=args.border,
                        group_px=args.group, tone_match=not digital)
    m = RunMetrics()
    m.start()
    result: dict = {
        "version": __version__,
        "reference": str(args.reference.resolve()),
        "scan": str(args.scan.resolve()),
        "page": args.page,
        "scan_page": args.scan_page,
        "dpi": args.dpi,
        "params": vars(params),
        "mode": "photo" if args.photo else ("digital" if digital else "scanner"),
        "options": {"local_align": args.local_align, "substrate_mask": args.substrate_mask, "flatten": args.flatten},
    }
    try:
        if not digital and not args.photo:  # a scanner writes its resolution into the file: trust it over the form
            file_dpi = _file_dpi(args.scan)
            if file_dpi and abs(file_dpi - args.dpi) > 0.02 * args.dpi:
                log.warning("the scan file says %d DPI, not %d: using %d", file_dpi, args.dpi, file_dpi)
                result["dpi_from_file"] = {"chosen": args.dpi, "used": file_dpi}
                args.dpi = result["dpi"] = file_dpi
        with m.stage("load_ref"):
            ref = load_any(args.reference, args.dpi, args.page)
        with m.stage("load_scan"):
            # PDF vs PDF: anti-aliased render, so stems aren't snapped to a different pixel grid
            scan = load_any(args.scan, args.dpi, args.scan_page, supersample=4 if digital else 1)
        log.info("reference %dx%d, scan %dx%d", ref.shape[1], ref.shape[0], scan.shape[1], scan.shape[0])

        ups: list[Up] = []
        located = None  # the carton on the design page, as used to find the ups
        if not args.single:
            with m.stage("find_ups"):
                ref, scan, located, ups = _find_layout(ref, scan, args, digital, result)
        is_sheet = args.sheet or len(ups) > 1 or (args.ups or 0) > 1
        if is_sheet and not ups:
            raise ValueError("no copy of the design found on the sheet (wrong design, or not a full-sheet scan?)")
        result["layout"] = "sheet" if is_sheet else "single"

        ignore = None
        if args.ignore_mask:
            ignore = imread(args.ignore_mask, cv2.IMREAD_GRAYSCALE)
            if ignore is None:
                raise ValueError(f"could not read ignore mask {args.ignore_mask}")
            if ignore.shape != ref.shape[:2]:
                ignore = cv2.resize(ignore, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST)
            ignore = np.where(ignore > 127, 255, 0).astype(np.uint8)

        expected = _load_expected(args.expected, ref.shape[:2], args.dpi)
        args.skip_text = expected[1]  # words centred here are not checked
        if expected[0]:
            result["expected_areas"] = expected[0]
            ignore = expected[1] if ignore is None else cv2.bitwise_or(ignore, expected[1])
            log.info("%d area(s) marked as expected: not checked", len(expected[0]))
        # Design pages carry tables and white space around the carton, and a dieline that is
        # never printed: compare only the carton itself, and report what was left out.
        # On a sheet, what lies around the carton belongs to its neighbours, whatever the design's format.
        carton = None
        if is_sheet or (is_pdf(args.reference) and not digital and not args.photo):
            area = located if located is not None else carton_mask(ref)
            if not digital and not args.photo:
                carton = area
            if area is not None:
                outside = cv2.bitwise_not(area)
                if carton is None:  # the cut edge itself, where the design meets the neighbouring up
                    outside = cv2.dilate(outside, np.ones((2 * args.border + 1,) * 2, np.uint8))
                ignore = outside if ignore is None else cv2.bitwise_or(ignore, outside)
                args.skip_text = outside if args.skip_text is None else cv2.bitwise_or(args.skip_text, outside)
            if carton is not None:
                die = dieline_mask(args.reference, ref.shape[:2], args.dpi, args.page) if is_pdf(args.reference) else None
                if die is not None:
                    ignore = cv2.bitwise_or(ignore, die)
                result["design_area"] = {"carton_share": round(cv2.countNonZero(carton) / carton.size, 3),
                                         "dieline_ignored": die is not None}
                log.info("design: carton is %.0f%% of the page; rest ignored; dieline %s",
                         100 * cv2.countNonZero(carton) / carton.size, "ignored" if die is not None else "not found")
        if is_sheet:
            status = _inspect_sheet(ref, scan, ups, ignore, args, params, out_dir, m, result, carton, located)
        else:
            part = _inspect_one(ref, scan, ignore, args, params, out_dir, m, ref_mask=carton)
            del scan
            status = part.pop("status")
            result.update(part)
            result["status"] = status
        code = 1 if status == "fail" else 0
    except (AlignmentError, ValueError, OSError) as e:
        log.error("%s", e)
        result["status"] = "error"
        result["error"] = str(e)
        code = 2
    finally:
        m.stop()
        result["metrics"] = m.to_dict()
        write_json(out_dir / "result.json", result)
        log.info("status=%s  total %.2fs  peak RSS %.1f MB  -> %s",
                 result.get("status"), result["metrics"]["total_seconds"],
                 result["metrics"]["peak_rss_mb"], out_dir / "result.json")
    return code


def _find_layout(ref: np.ndarray, scan: np.ndarray, args: argparse.Namespace, digital: bool, result: dict
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[Up]]:
    """Look at the scan like a person would: how large is the design on it, how many copies are there, which
    way does each one face? Returns (design at the scan's scale, scan, carton mask, ups).

    A single up is left exactly as scanned (its alignment handles any direction)."""
    mask = carton_mask(ref)
    sv = None if digital else survey(ref, scan, mask)  # PDFs have their true size
    fitted, fitted_mask, dpi, sheet = ref, mask, args.dpi, scan
    if sv is not None and abs(sv.scale - 1) > 0.03:
        dpi = args.dpi * sv.scale
        dpi = next((d for d in STANDARD_DPI if abs(d - dpi) <= 0.02 * d), round(dpi))
        if args.reference.suffix.lower() == ".pdf":
            fitted = load_any(args.reference, dpi, args.page)
        else:
            f = dpi / args.dpi
            fitted = cv2.resize(ref, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        fitted_mask = carton_mask(fitted)
    if sv is not None and abs(sv.tilt) > 1.5:
        sheet = straighten(scan, sv.tilt)
    ups = find_ups(fitted, sheet, fitted_mask)
    if not args.sheet:
        ups = [u for u in ups if u.score >= MIN_UP_SCORE] if len(ups) > 1 else ups
    several = args.sheet or len(ups) > 1
    if not several:
        sheet = scan
    if dpi != args.dpi and (several or not args.photo):  # one up in a photo: its own tolerances assume the chosen DPI
        log.warning("the design's size on the scan means %d DPI, not %d: using %d", dpi, args.dpi, dpi)
        result["dpi_measured"] = {"chosen": args.dpi, "used": dpi}
        args.dpi = result["dpi"] = dpi
        ref, mask = fitted, fitted_mask
    return ref, sheet, mask, ups


def _file_dpi(path: Path) -> int | None:
    """The resolution stored in a TIFF/PNG/JPEG scan, if it is a believable scanner setting."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            d = im.info.get("dpi")
    except Exception:  # noqa: BLE001 - not an image Pillow can read: keep the chosen DPI
        return None
    if not d:
        return None
    v = round(float(d[0]))
    return v if 150 <= v <= 2400 and abs(float(d[0]) - float(d[1])) < 1 else None


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv), argv)


def _inspect_one(ref: np.ndarray, scan: np.ndarray, ignore: np.ndarray | None, args: argparse.Namespace,
                 params: DiffParams, out_dir: Path, m: RunMetrics, prefix: str = "", label: str = "",
                 ref_mask: np.ndarray | None = None, sheet_text: bool = False,
                 guess: np.ndarray | None = None, area: np.ndarray | None = None) -> dict:
    """Align one up to the design and run the whole-image diff + text check on it.

    Writes <prefix>heatmap.png / <prefix>heatmap_preview.jpg / crops/<prefix>*.jpg and
    returns this up's part of result.json (status, alignment, regions, text).
    guess, area: for an up on a sheet, its rough place in the crop and the carton on the design page."""
    out: dict = {}
    with m.stage(f"{prefix}align"):
        ref_sub = substrate_mask(ref) if (args.substrate_mask or args.flatten) else None
        if ref_sub is not None and area is not None:
            ref_sub = cv2.bitwise_and(ref_sub, area)
        al = align(ref, scan, use_ecc=not args.no_ecc, use_local=args.local_align,
                   ref_mask=ref_sub if ref_sub is not None else ref_mask if ref_mask is not None else area,
                   rigid=ref_mask is not None, guess=guess)
    out["alignment"] = {
        "homography": np.round(al.homography, 6).tolist(),
        "coarse_inliers": al.coarse_inliers,
        "ecc_correlation": al.ecc_score,
        "local_max_px": al.local_max_px,
        "turned": al.turned,
    }

    ref_cmp, scan_cmp, valid = ref, al.warped, al.valid_mask
    if args.substrate_mask or args.flatten:
        with m.stage(f"{prefix}photo_prep"):
            scan_sub = cv2.bitwise_and(substrate_mask(al.warped), al.valid_mask)
            if args.substrate_mask:
                valid = cv2.bitwise_and(ref_sub, scan_sub)
            if args.flatten:
                ref_cmp = flatten_illumination(ref, ref_sub)
                scan_cmp = flatten_illumination(al.warped, scan_sub)
            del ref_sub, scan_sub
    if args.save_aligned:
        save_rgb(out_dir / f"{prefix}aligned_scan.png", al.warped)
        save_rgb(out_dir / "reference.png", ref)

    # Live text + blocks found in the design image (text exported as outlines). Blocks are
    # checked one by one wherever they are printed, so the whole-image diff only has to find
    # gross changes elsewhere: it skips the blocks' search areas and tolerates moved edges.
    words, n_live = [], 0
    if (args.reference.suffix.lower() == ".pdf" or sheet_text) and not args.no_text:
        words = extract_words(args.reference, args.page) if args.reference.suffix.lower() == ".pdf" else []
        skip = args.skip_text
        if skip is not None:  # e.g. a proof date on the design that is never printed, or the page's colour table
            s_ = args.dpi / 72.0
            words = [w for w in words if not skip[
                min(skip.shape[0] - 1, max(0, round((w.bbox[1] + w.bbox[3]) / 2 * s_))),
                min(skip.shape[1] - 1, max(0, round((w.bbox[0] + w.bbox[2]) / 2 * s_)))]]
        n_live = len(words)
        if ref_mask is not None:
            words = words + blocks_from_design(ref, ref_mask, ignore, args.dpi, words)
    diff_params, diff_ignore = params, ignore
    if ref_mask is not None and words:
        k, s = args.dpi / 300.0, args.dpi / 72.0
        pad = round(BLOCK_SEARCH_PX * k)
        diff_ignore = ignore.copy()
        for w in words:
            diff_ignore[max(0, int(w.bbox[1] * s) - pad):int(w.bbox[3] * s) + pad,
                        max(0, int(w.bbox[0] * s) - pad):int(w.bbox[2] * s) + pad] = 255
        diff_params = replace(params, tolerance_px=round(8 * k))
    with m.stage(f"{prefix}diff"):
        dr = detect(ref_cmp, scan_cmp, valid, diff_params, args.dpi, diff_ignore)
    del ref_cmp, scan_cmp

    if sheet_text:  # the text is checked once all ups are aligned, see _inspect_sheet
        out["_warped"], out["_valid"], out["_words"], out["_live"] = al.warped, valid, words, n_live
    text_flags = []
    if args.reference.suffix.lower() == ".pdf" and not args.no_text and not sheet_text:
        with m.stage(f"{prefix}text"):
            if words:
                tp = TextParams(min_mass=TextParams.min_mass if args.text_mass is None else args.text_mass,
                                min_excess=args.text_excess, tolerance_px=args.text_tol,
                                search_px=BLOCK_SEARCH_PX if ref_mask is not None else TextParams.search_px)
                renderer = RefRenderer(args.reference, args.page, args.dpi)
                try:
                    tr = check_text(ref, al.warped, valid, words, args.dpi, tp, renderer, ignore,
                                    photos=photo_mask(args.reference, ref.shape[:2], args.dpi, args.page))
                finally:
                    renderer.close()
                text_flags = tr.flags
                out["text"] = {"words": tr.words, "live_words": n_live, "moved": tr.moved,
                               "pictures_coarse": photo_mask(args.reference, ref.shape[:2], args.dpi, args.page) is not None,
                               "flagged": len(tr.flags), "unchecked": tr.unchecked,
                               "params": vars(tp),
                               "flags": [f.to_dict() | {"message": f.message, "label": f"{label}T{f.id}",
                                                        "crop": f"crops/{prefix}text_{f.id}.jpg"}
                                         for f in tr.flags]}
            else:
                log.warning("reference PDF has no text layer (exported as outlines/image?): "
                            "text check skipped")
                out["text"] = {"words": 0, "flagged": 0, "unchecked": [], "flags": [],
                               "warning": "no text layer in the reference PDF"}
    with m.stage(f"{prefix}render"):
        heat = render_heatmap(ref, dr.de_map, dr.flag_mask, dr.regions, params.threshold_de, text_flags)
        save_rgb(out_dir / f"{prefix}heatmap.png", heat)
        save_preview(out_dir / f"{prefix}heatmap_preview.jpg", heat)
        imwrite(out_dir / f"{prefix}flag_mask.png", dr.flag_mask)
        if args.save_crops:
            save_region_crops(out_dir / "crops", ref, al.warped, dr.regions, prefix=f"{prefix}region")
            save_region_crops(out_dir / "crops", ref, al.warped, text_flags, prefix=f"{prefix}text")
    del heat, al

    out["status"] = "fail" if dr.regions or text_flags else "pass"
    out["region_count"] = len(dr.regions) + len(text_flags)
    out["regions"] = [r.to_dict() | {"label": f"{label}#{r.id}", "crop": f"crops/{prefix}region_{r.id}.jpg"}
                      for r in dr.regions]
    for r in dr.regions[:20]:
        log.info("%sregion %2d  at (%d,%d) %dx%d px  [%.1f,%.1f mm]  area %d  max ΔE %.1f",
                 label, r.id, r.x, r.y, r.w, r.h, r.x_mm, r.y_mm, r.area_px, r.max_de)
    for f in text_flags[:20]:
        log.info("%stext %2d  at (%d,%d) %dx%d px  [%.1f,%.1f mm]  %s", label, f.id, f.x, f.y, f.w, f.h,
                 f.x_mm, f.y_mm, f.message)
    return out


def _load_expected(path: Path | None, shape: tuple[int, int], dpi: int, pad_mm: float = 2.0) -> tuple[list, np.ndarray | None]:
    """Areas marked as intended differences. The margin allows for ups sitting a little apart."""
    if path is None or not path.exists():
        return [], None
    areas = json.loads(path.read_text(encoding="utf-8"))
    if not areas:
        return [], None
    mask = np.zeros(shape, np.uint8)
    px = dpi / 25.4
    for a in areas:
        x0, y0 = round((a["x_mm"] - pad_mm) * px), round((a["y_mm"] - pad_mm) * px)
        x1, y1 = round((a["x_mm"] + a["w_mm"] + pad_mm) * px), round((a["y_mm"] + a["h_mm"] + pad_mm) * px)
        mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 255
    return areas, mask


def _common_regions(regions: list[dict], ups: list[dict], dpi: int) -> list[dict]:
    """A difference found at the same spot on half the ups or more is shown once, as "All ups"."""
    n = sum(u["status"] != "error" for u in ups)
    if n < 3:
        return regions
    near = round(12 * dpi / 300)

    def same(a: dict, b: dict) -> bool:  # overlap, not centres: a long edge's measured length varies
        return (a["x"] - near < b["x"] + b["w"] and b["x"] - near < a["x"] + a["w"] and
                a["y"] - near < b["y"] + b["h"] and b["y"] - near < a["y"] + a["h"])

    out, common = [], []
    for r in regions:
        if 2 * len({o["up"] for o in regions if same(r, o)}) < n:
            out.append(r)
        elif not any(same(r, c) for c in common):
            common.append(r)
    for i, r in enumerate(common, 1):
        r.update(up=0, label=f"All ups · #{i}")
    return common + out


def _sheet_extra_print(ref: np.ndarray, pending: list, ignore: np.ndarray | None, carton: np.ndarray,
                       args: argparse.Namespace, out_dir: Path, text: dict, everywhere: bool = True) -> None:
    """Printing the design doesn't have. Found on most ups = reported once, as "every up"
    (everywhere=False: this is one up checked on its own)."""
    found_at = text.pop("_found_at", {})
    found = [extra_print(ref, p[2], carton, ignore, args.dpi, BLOCK_SEARCH_PX, found_at.get(ui))
             for ui, p in enumerate(pending)]
    near = round(30 * args.dpi / 300)
    def same(a, b) -> bool:
        return abs(a.x + a.w / 2 - b.x - b.w / 2) <= near and abs(a.y + a.h / 2 - b.y - b.h / 2) <= near
    common: list = []
    for ui, (up, entry, warped, _) in enumerate(pending):
        for n, f in enumerate(found[ui], 1):
            f.kind, msg = "extra print", "Printing where the design has nothing"
            if everywhere and 2 * sum(any(same(f, g) for g in fl) for fl in found) >= len(pending):
                if not any(same(f, c) for c in common):
                    common.append(f)
                    f.id = len(common)
                    if args.save_crops:
                        save_region_crops(out_dir / "crops", ref, warped, [f], prefix="all_extra")
                    text["flags"].append(f.to_dict() | {"message": msg + " (on every up)", "up": 0,
                                                        "label": f"All ups · E{f.id}", "crop": f"crops/all_extra_{f.id}.jpg"})
            else:
                f.id = n
                if args.save_crops:
                    save_region_crops(out_dir / "crops", ref, warped, [f], prefix=f"up{up.index}_extra")
                text["flags"].append(f.to_dict() | {"message": msg, "up": up.index, "label": f"Up {up.index} · E{n}",
                                                    "crop": f"crops/up{up.index}_extra_{n}.jpg"})
                entry["status"] = "fail"
                entry["region_count"] = (entry["region_count"] or 0) + 1


def _sheet_text(ref: np.ndarray, pending: list, words: list, n_live: int, ignore: np.ndarray | None,
                args: argparse.Namespace, out_dir: Path, text: dict, sheet_info: dict,
                everywhere: bool = True) -> None:
    """Ups against each other, then the design against the sheet's combined print.
    everywhere=False: `pending` is one up checked on its own, so its flags are that up's."""
    mass = SHEET_TEXT_MASS if args.text_mass is None else args.text_mass
    tp = TextParams(min_mass=mass, min_excess=args.text_excess, tolerance_px=args.text_tol,
                    search_px=BLOCK_SEARCH_PX)
    is_pdf = args.reference.suffix.lower() == ".pdf"
    photos = photo_mask(args.reference, ref.shape[:2], args.dpi, args.page) if is_pdf else None
    sc = check_sheet(ref, [p[2] for p in pending], [p[3] for p in pending], words, args.dpi, tp, ignore,
                     up_mass=args.up_mass, photos=photos, wide_px=WIDE_SEARCH_PX)
    text["_found_at"] = sc.found_at
    text["words"], text["live_words"] = len(words), n_live
    text["moved"] = text.get("moved", []) + sc.moved
    text["pictures_coarse"] = photos is not None
    if everywhere:
        text["ups_compared"] = len(pending)
    for ui, (up, entry, warped, _) in enumerate(pending):
        flags = sc.up_flags.get(ui, [])
        if args.save_crops:
            save_region_crops(out_dir / "crops", ref, warped, flags, prefix=f"up{up.index}_text")
        text["flags"] += [f.to_dict() | {"message": f.message + " (differs from the other ups)", "up": up.index,
                                         "label": f"Up {up.index} · T{f.id}",
                                         "crop": f"crops/up{up.index}_text_{f.id}.jpg"} for f in flags]
        if flags:
            entry["status"] = "fail"
            entry["region_count"] = (entry["region_count"] or 0) + len(flags)
    # Search little: the combined print is already placed where the design has each block.
    near = TextParams(min_mass=mass, min_excess=args.text_excess, tolerance_px=args.text_tol)
    with_render = RefRenderer(args.reference, args.page, args.dpi) if is_pdf else None
    try:
        tr = check_text(ref, None, None, words, args.dpi, near, with_render, ignore, sc.combined, photos)
    finally:
        if with_render is not None:
            with_render.close()
    text["unchecked"] += tr.unchecked
    own = None if everywhere else pending[0][0].index
    crops = "all_text" if own is None else f"up{own}_text"
    if args.save_crops:  # show a real up, not the combined print
        save_region_crops(out_dir / "crops", ref, pending[len(pending) // 2][2], tr.flags, prefix=crops,
                          printed_at={b: (dx, dy) for b, (_, _, _, _, dx, dy) in
                                      sc.block_at.get(len(pending) // 2, {}).items()})
    text["flags"] += [f.to_dict() | {"message": f.message + (" (on every up)" if own is None else ""), "up": own or 0,
                                     "label": ("All ups" if own is None else f"Up {own}") + f" · T{f.id}",
                                     "crop": f"crops/{crops}_{f.id}.jpg"} for f in tr.flags]
    sheet_info["design_vs_print_flags"] = sheet_info.get("design_vs_print_flags", 0) + len(tr.flags)
    # Much of the design not found at all: the file is laid out differently from the print (an
    # approval drawing with the panels in another order or spacing), so the flags mean little.
    missing = sum(f.kind == "word mismatch" for f in tr.flags)
    if words and missing >= 0.25 * len(words):
        sheet_info["layout_mismatch"] = round(missing / len(words), 2)
        log.warning("%d of %d design blocks not found on the print: the design layout probably differs from the sheet",
                    missing, len(words))


def _inspect_sheet(ref: np.ndarray, sheet: np.ndarray, ups: list[Up], ignore: np.ndarray | None, args: argparse.Namespace,
                   params: DiffParams, out_dir: Path, m: RunMetrics, result: dict,
                   carton: np.ndarray | None = None, located: np.ndarray | None = None) -> str:
    """Inspect each up that was found on the sheet; fills result, returns the sheet status."""
    ox = oy = 0  # the part of the design page that was looked for on the sheet
    if located is not None:
        ys, xs = np.nonzero(located)
        ox, oy = int(xs.min()), int(ys.min())
    sheet_info: dict = {"expected_ups": args.ups, "found_ups": len(ups), "ups": []}
    regions: list[dict] = []
    text: dict = {"words": 0, "flagged": 0, "unchecked": [], "flags": []}
    pending: list[tuple] = []  # (up, entry, aligned scan, valid) waiting for the sheet-wide text check
    sheet_words: list = []
    sheet_live = 0
    for up in ups:
        prefix, label = f"up{up.index}_", f"Up {up.index} · "
        entry = up.to_dict()
        try:
            crop, (cx, cy) = crop_up(sheet, up, min_margin=round(WIDE_SEARCH_PX * args.dpi / 300))
            part = _inspect_one(ref, crop, ignore, args, params, out_dir, m, prefix, label, carton,
                                sheet_text=carton is not None and not args.no_text,
                                guess=np.float64([[1, 0, ox - cx], [0, 1, oy - cy], [0, 0, 1]]), area=located)
        except AlignmentError as e:  # this up can't be checked: the sheet fails, the others still run
            log.error("up %d: %s", up.index, e)
            entry.update(status="error", error=str(e), region_count=None)
            sheet_info["ups"].append(entry)
            continue
        entry.update(status=part["status"], region_count=part["region_count"],
                     heatmap=f"{prefix}heatmap_preview.jpg", alignment=part["alignment"],
                     rotation=(up.rotation + part["alignment"]["turned"]) % 360)
        if "_warped" in part:
            pending.append((up, entry, part.pop("_warped"), part.pop("_valid")))
            sheet_words, sheet_live = part.pop("_words"), part.pop("_live")
        sheet_info["ups"].append(entry)
        regions += [r | {"up": up.index} for r in part["regions"]]
        if "text" in part:
            tp = part["text"]
            text["words"] = tp["words"]
            text["live_words"] = tp.get("live_words", 0)
            text["moved"] = text.get("moved", []) + [b | {"up": up.index} for b in tp.get("moved", [])]
            text["flags"] += [f | {"up": up.index} for f in tp["flags"]]
            text["unchecked"] += [f"up {up.index}: {w}" for w in tp["unchecked"]]
            if "warning" in tp:
                text["warning"] = tp["warning"]
    if pending and sheet_words:
        with m.stage("sheet_text"):
            # With two ups there is no majority to say which one is odd, so each is held against the design alone.
            groups = [pending] if len(pending) >= 3 else [[p] for p in pending]
            found_at = {}
            for group in groups:
                shared = len(pending) >= 3
                _sheet_text(ref, group, sheet_words, sheet_live, ignore, args, out_dir, text, sheet_info, shared)
                found_at.update({group[ui][0].index: boxes for ui, boxes in text.get("_found_at", {}).items()})
                _sheet_extra_print(ref, group, ignore, carton, args, out_dir, text, shared)
        # The whole-image diff skips only the area around each block's design position: design content
        # printed further away (found there by the block check, which compares its content) is not new.

        def at_found_block(r: dict) -> bool:
            cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
            boxes = found_at.get(r["up"], [])
            return any(x0 + dx <= cx <= x1 + dx and y0 + dy <= cy <= y1 + dy for x0, y0, x1, y1, dx, dy in boxes)
        regions = [r for r in regions if not at_found_block(r)]
    elif pending:
        log.warning("nothing to check as text on this design")
    regions = _common_regions(regions, sheet_info["ups"], args.dpi)
    for u in sheet_info["ups"]:  # an up fails for its own faults; shared ones fail the sheet
        if u["status"] != "error":
            own = sum(r.get("up") == u["index"] for r in regions) + sum(f.get("up") == u["index"] for f in text["flags"])
            u.update(status="fail" if own else "pass", region_count=own)
    del pending
    text["flagged"] = len(text["flags"])

    problems = []
    if args.ups is not None and len(ups) != args.ups:
        problems.append(f"expected {args.ups} ups on the sheet, found {len(ups)}")
    bad = [u["index"] for u in sheet_info["ups"] if u["status"] == "error"]
    if bad:
        problems.append("could not align up " + ", ".join(map(str, bad)))
    sheet_info["problems"] = problems
    sheet_info["unrecognised"] = [] if args.photo else uncovered_print(sheet, ups)  # a photo shows the table too
    if sheet_info["unrecognised"]:
        log.warning("%d printed area(s) as large as an up don't match the design", len(sheet_info["unrecognised"]))
    for pr in problems:
        log.error("sheet: %s", pr)

    with m.stage("render_sheet"):
        save_sheet_overview(out_dir, sheet, sheet_info["ups"], unrecognised=sheet_info["unrecognised"])
    result.update(sheet=sheet_info, regions=regions, text=text,
                  region_count=len(regions) + len(text["flags"]))
    status = "fail" if problems or regions or text["flags"] or any(u["status"] != "pass" for u in sheet_info["ups"]) \
        else "pass"
    result["status"] = status
    return status
