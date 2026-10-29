"""Milestone 1 CLI: one reference PDF + one single-up scan -> heatmap + flagged regions.

Exit codes: 0 = pass (no regions), 1 = fail (regions flagged), 2 = error.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .align import AlignmentError, align
from .diff import DiffParams, detect
from .imageio import imread, imwrite, load_any, save_rgb
from .metrics import RunMetrics
from .photo import flatten_illumination, substrate_mask
from .report import render_heatmap, save_preview, save_region_crops, save_sheet_overview, write_json
from .text import RefRenderer, TextParams, check_text, extract_words
from .ups import crop_up, find_ups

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
SCANNER_DEFAULTS = {"tolerance": 2, "threshold": 30.0}
DIGITAL_DEFAULTS = {"tolerance": 1, "blur": 0.7, "threshold": 4.0}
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
                   help="the scan is a full sheet with several ups of the design: find and check each one")
    p.add_argument("--ups", type=int, default=None,
                   help="with --sheet: how many ups the sheet should have (a different count fails the sheet)")
    p.add_argument("--no-text", action="store_true", help="skip the character-level text check")
    p.add_argument("--text-mass", type=float, default=TextParams.min_mass,
                   help="text check: min summed ink difference to flag, px² at 300 DPI (lower = more sensitive)")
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
        with m.stage("load_ref"):
            ref = load_any(args.reference, args.dpi, args.page)
        with m.stage("load_scan"):
            # PDF vs PDF: anti-aliased render, so stems aren't snapped to a different pixel grid
            scan = load_any(args.scan, args.dpi, args.scan_page, supersample=4 if digital else 1)
        log.info("reference %dx%d, scan %dx%d", ref.shape[1], ref.shape[0], scan.shape[1], scan.shape[0])

        ignore = None
        if args.ignore_mask:
            ignore = imread(args.ignore_mask, cv2.IMREAD_GRAYSCALE)
            if ignore is None:
                raise ValueError(f"could not read ignore mask {args.ignore_mask}")
            if ignore.shape != ref.shape[:2]:
                ignore = cv2.resize(ignore, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST)
            ignore = np.where(ignore > 127, 255, 0).astype(np.uint8)

        if args.sheet:
            status = _inspect_sheet(ref, scan, ignore, args, params, out_dir, m, result)
        else:
            part = _inspect_one(ref, scan, ignore, args, params, out_dir, m)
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


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv), argv)


def _inspect_one(ref: np.ndarray, scan: np.ndarray, ignore: np.ndarray | None, args: argparse.Namespace,
                 params: DiffParams, out_dir: Path, m: RunMetrics, prefix: str = "", label: str = "") -> dict:
    """Align one up to the design and run the whole-image diff + text check on it.

    Writes <prefix>heatmap.png / <prefix>heatmap_preview.jpg / crops/<prefix>*.jpg and
    returns this up's part of result.json (status, alignment, regions, text)."""
    out: dict = {}
    with m.stage(f"{prefix}align"):
        ref_sub = substrate_mask(ref) if (args.substrate_mask or args.flatten) else None
        al = align(ref, scan, use_ecc=not args.no_ecc, use_local=args.local_align, ref_mask=ref_sub)
    out["alignment"] = {
        "homography": np.round(al.homography, 6).tolist(),
        "coarse_inliers": al.coarse_inliers,
        "ecc_correlation": al.ecc_score,
        "local_max_px": al.local_max_px,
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

    with m.stage(f"{prefix}diff"):
        dr = detect(ref_cmp, scan_cmp, valid, params, args.dpi, ignore)
    del ref_cmp, scan_cmp

    text_flags = []
    if args.reference.suffix.lower() == ".pdf" and not args.no_text:
        with m.stage(f"{prefix}text"):
            words = extract_words(args.reference, args.page)
            if words:
                tp = TextParams(min_mass=args.text_mass, min_excess=args.text_excess,
                                tolerance_px=args.text_tol)
                renderer = RefRenderer(args.reference, args.page, args.dpi)
                try:
                    tr = check_text(ref, al.warped, valid, words, args.dpi, tp, renderer)
                finally:
                    renderer.close()
                text_flags = tr.flags
                out["text"] = {"words": tr.words, "flagged": len(tr.flags), "unchecked": tr.unchecked,
                               "params": vars(tp),
                               "flags": [f.to_dict() | {"message": f.message, "label": f"{label}T{f.id}",
                                                        "crop": f"crops/{prefix}text_{f.id}.jpg"}
                                         for f in tr.flags]}
            else:
                log.warning("reference PDF has no text layer (exported as outlines/image?): "
                            "text check skipped")
                out["text"] = {"words": 0, "flagged": 0, "unchecked": [], "flags": [],
                               "warning": "no text layer in the reference PDF"}
    del valid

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


def _inspect_sheet(ref: np.ndarray, sheet: np.ndarray, ignore: np.ndarray | None, args: argparse.Namespace,
                   params: DiffParams, out_dir: Path, m: RunMetrics, result: dict) -> str:
    """Find every up on the sheet and inspect each one; fills result, returns the sheet status."""
    with m.stage("find_ups"):
        ups = find_ups(ref, sheet)
    if not ups:
        raise ValueError("no copy of the design found on the sheet (wrong design, or not a full-sheet scan?)")
    sheet_info: dict = {"expected_ups": args.ups, "found_ups": len(ups), "ups": []}
    regions: list[dict] = []
    text: dict = {"words": 0, "flagged": 0, "unchecked": [], "flags": []}
    for up in ups:
        prefix, label = f"up{up.index}_", f"Up {up.index} · "
        entry = up.to_dict()
        try:
            part = _inspect_one(ref, crop_up(sheet, up), ignore, args, params, out_dir, m, prefix, label)
        except AlignmentError as e:  # this up can't be checked: the sheet fails, the others still run
            log.error("up %d: %s", up.index, e)
            entry.update(status="error", error=str(e), region_count=None)
            sheet_info["ups"].append(entry)
            continue
        entry.update(status=part["status"], region_count=part["region_count"],
                     heatmap=f"{prefix}heatmap_preview.jpg", alignment=part["alignment"])
        sheet_info["ups"].append(entry)
        regions += [r | {"up": up.index} for r in part["regions"]]
        if "text" in part:
            tp = part["text"]
            text["words"] = tp["words"]
            text["flags"] += [f | {"up": up.index} for f in tp["flags"]]
            text["unchecked"] += [f"up {up.index}: {w}" for w in tp["unchecked"]]
            if "warning" in tp:
                text["warning"] = tp["warning"]
    text["flagged"] = len(text["flags"])

    problems = []
    if args.ups is not None and len(ups) != args.ups:
        problems.append(f"expected {args.ups} ups on the sheet, found {len(ups)}")
    bad = [u["index"] for u in sheet_info["ups"] if u["status"] == "error"]
    if bad:
        problems.append("could not align up " + ", ".join(map(str, bad)))
    sheet_info["problems"] = problems
    for pr in problems:
        log.error("sheet: %s", pr)

    with m.stage("render_sheet"):
        save_sheet_overview(out_dir, sheet, sheet_info["ups"])
    result.update(sheet=sheet_info, regions=regions, text=text,
                  region_count=len(regions) + len(text["flags"]))
    status = "fail" if problems or any(u["status"] != "pass" for u in sheet_info["ups"]) else "pass"
    result["status"] = status
    return status
