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
from .report import render_heatmap, save_preview, save_region_crops, write_json
from .text import RefRenderer, TextParams, check_text, extract_words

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

        with m.stage("align"):
            ref_sub = substrate_mask(ref) if (args.substrate_mask or args.flatten) else None
            al = align(ref, scan, use_ecc=not args.no_ecc, use_local=args.local_align, ref_mask=ref_sub)
        del scan
        result["alignment"] = {
            "homography": np.round(al.homography, 6).tolist(),
            "coarse_inliers": al.coarse_inliers,
            "ecc_correlation": al.ecc_score,
            "local_max_px": al.local_max_px,
        }

        ref_cmp, scan_cmp, valid = ref, al.warped, al.valid_mask
        if args.substrate_mask or args.flatten:
            with m.stage("photo_prep"):
                scan_sub = cv2.bitwise_and(substrate_mask(al.warped), al.valid_mask)
                if args.substrate_mask:
                    valid = cv2.bitwise_and(ref_sub, scan_sub)
                if args.flatten:
                    ref_cmp = flatten_illumination(ref, ref_sub)
                    scan_cmp = flatten_illumination(al.warped, scan_sub)
                del ref_sub, scan_sub
        if args.save_aligned:
            save_rgb(out_dir / "aligned_scan.png", al.warped)
            save_rgb(out_dir / "reference.png", ref)

        with m.stage("diff"):
            dr = detect(ref_cmp, scan_cmp, valid, params, args.dpi, ignore)
        del ref_cmp, scan_cmp

        text_flags = []
        if args.reference.suffix.lower() == ".pdf" and not args.no_text:
            with m.stage("text"):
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
                    result["text"] = {"words": tr.words, "flagged": len(tr.flags), "unchecked": tr.unchecked,
                                      "params": vars(tp), "flags": [f.to_dict() | {"message": f.message}
                                                                    for f in tr.flags]}
                else:
                    log.warning("reference PDF has no text layer (exported as outlines/image?): "
                                "text check skipped")
                    result["text"] = {"words": 0, "flagged": 0, "unchecked": [], "flags": [],
                                      "warning": "no text layer in the reference PDF"}
        del valid

        with m.stage("render"):
            heat = render_heatmap(ref, dr.de_map, dr.flag_mask, dr.regions, params.threshold_de, text_flags)
            save_rgb(out_dir / "heatmap.png", heat)
            save_preview(out_dir / "heatmap_preview.jpg", heat)
            imwrite(out_dir / "flag_mask.png", dr.flag_mask)
            if args.save_crops:
                save_region_crops(out_dir / "crops", ref, al.warped, dr.regions)
                save_region_crops(out_dir / "crops", ref, al.warped, text_flags, prefix="text")
        del heat, al

        status = "fail" if dr.regions or text_flags else "pass"
        result["status"] = status
        result["region_count"] = len(dr.regions) + len(text_flags)
        result["regions"] = [r.to_dict() for r in dr.regions]
        for r in dr.regions[:20]:
            log.info("region %2d  at (%d,%d) %dx%d px  [%.1f,%.1f mm]  area %d  max ΔE %.1f",
                     r.id, r.x, r.y, r.w, r.h, r.x_mm, r.y_mm, r.area_px, r.max_de)
        for f in text_flags[:20]:
            log.info("text %2d  at (%d,%d) %dx%d px  [%.1f,%.1f mm]  %s", f.id, f.x, f.y, f.w, f.h,
                     f.x_mm, f.y_mm, f.message)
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
