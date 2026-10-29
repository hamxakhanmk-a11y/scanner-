"""Planted text-defect benchmark: how small a text error does the pipeline reliably catch?

Builds a carton-like reference PDF with one line of pharma-style text per (language, font
size), then for each defect kind prints a defective copy, "scans" it (stretch, rotation,
scanner blur/tone/noise) and runs the normal CLI on it. A planted defect counts as caught
when a flagged region overlaps it. Prints a detection table (defect kind x font size) and
the false alarms on a clean scan.

Defect kinds (two per text line, one line per language x size):
  swap_digit     "500" printed as "580" (wrong file version)
  swap_letter    one letter replaced by a similar one
  dot_missing    the decimal point in "0.5" not printed
  char_missing   one character (Urdu: one ligature) not printed
  void_<mm>      unprinted spot of that diameter inside a stroke (hickey / plate damage)
  cut_<mm>       unprinted horizontal line of that width across a character (scratch)
  spot_<mm>      ink spot of that diameter in the text line (looks like a stray period)

Usage:
  python scripts/bench_text.py [--out bench_text] [--dpi 300] [-- extra CLI args...]
  python scripts/bench_text.py --dpi 600 -- --threshold 12 --min-area 4
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import pymupdf  # noqa: E402

from printinspect.cli import main as cli_main  # noqa: E402
from printinspect.imageio import imwrite  # noqa: E402

PT_PER_IN = 72
W_IN, H_IN = 6.0, 4.5
SIZES = [5, 6, 7, 8, 10]

# One line per language. Each line contains "500" and "0.5"; SWAPS lists same-width
# replacements so the rest of the line doesn't shift (a shift would be trivially caught).
LINES = {
    "en": "Each tablet contains Paracetamol BP 500 mg, Caffeine 65 mg. Dose 0.5 ml",
    "ru": "Каждая таблетка: парацетамол 500 мг, кофеин 65 мг. Доза 0.5 мл",
    "ur": "ہر گولی میں پیراسیٹامول 500 ملی گرام ہے۔ خوراک 0.5 ملی لیٹر",
}
SWAPS = {
    "swap_digit": {"en": ("500", "580"), "ru": ("500", "580"), "ur": ("500", "580")},
    "swap_letter": {"en": ("Caffeine", "Caffoine"), "ru": ("кофеин", "кофоин"), "ur": ("گولی", "کولی")},
}
RASTER_KINDS = ["dot_missing", "char_missing",
                "void_0.08", "void_0.12", "void_0.2",
                "cut_0.05", "cut_0.08", "cut_0.12",
                "spot_0.08", "spot_0.12", "spot_0.2", "spot_0.3"]
KINDS = list(SWAPS) + RASTER_KINDS


@dataclass
class Line:
    lang: str
    size: int
    rect: pymupdf.Rect      # points


def _font_dir(arg: Path | None) -> Path:
    for d in [arg, Path("C:/Windows/Fonts"), Path("/Library/Fonts"), Path("/usr/share/fonts/truetype/msttcorefonts")]:
        if d and (d / "arial.ttf").exists():
            return d
    raise SystemExit("arial.ttf not found; pass --fonts DIR (needs Latin + Cyrillic + Arabic glyphs)")


def make_pdf(path: Path, fonts: Path, swap: str | None = None) -> list[Line]:
    doc = pymupdf.open()
    page = doc.new_page(width=W_IN * PT_PER_IN, height=H_IN * PT_PER_IN)
    css = "@font-face {font-family: A; src: url(arial.ttf);} * {font-family: A; margin: 0;}"
    arch = pymupdf.Archive(str(fonts))
    lines: list[Line] = []
    y = 18.0
    for size in SIZES:
        for lang, text in LINES.items():
            if swap:
                old, new = SWAPS[swap][lang]
                text = text.replace(old, new, 1)
            rect = pymupdf.Rect(18, y, W_IN * PT_PER_IN - 18, y + size * 1.6)
            d = ' dir="rtl"' if lang == "ur" else ""
            page.insert_htmlbox(rect, f'<p{d} style="font-size:{size}pt">{text}</p>', css=css, archive=arch)
            lines.append(Line(lang, size, rect))
            y += size * 1.6 + 6
    doc.save(path)
    doc.close()
    return lines


def rasterize(path: Path, dpi: int) -> np.ndarray:
    with pymupdf.open(path) as doc:
        pix = doc[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def _line_px(line: Line, s: float, shape: tuple[int, int]) -> tuple[slice, slice]:
    r = line.rect
    y0, y1 = max(0, int(r.y0 * s) - 2), min(shape[0], int(r.y1 * s) + 2)
    return slice(y0, y1), slice(int(r.x0 * s), min(shape[1], int(r.x1 * s)))


def _ink_extent(ink: np.ndarray) -> tuple[int, int]:
    cols = np.flatnonzero(ink.any(axis=0))
    return int(cols[0]), int(cols[-1])


def plant_raster(img: np.ndarray, lines: list[Line], kind: str, dpi: int, ref_pdf: Path) -> list[tuple]:
    """Apply a raster defect to img (in place, hi-res) twice per line. Returns boxes (x,y,w,h) hi-res px."""
    s = dpi / PT_PER_IN
    mm = dpi / 25.4
    boxes = []
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ink_all = gray < 128
    rng = np.random.default_rng(abs(hash(kind)) % 2**32)
    if kind == "dot_missing":
        with pymupdf.open(ref_pdf) as doc:
            page = doc[0]
            for ln in lines:
                hits = page.search_for("0.5", clip=ln.rect)
                if not hits:
                    continue
                r = hits[0]
                cx0, cx1 = int((r.x0 + r.width * 0.3) * s), int((r.x0 + r.width * 0.7) * s)
                cy0, cy1 = int(r.y0 * s), int(r.y1 * s)
                sub = ink_all[cy0:cy1, cx0:cx1]
                n, lab, st, _ = cv2.connectedComponentsWithStats(sub.astype(np.uint8), connectivity=8)
                if n <= 1:
                    continue
                # the period: the component lowest on the line with a small, square-ish box
                k = max(range(1, n), key=lambda i: st[i, cv2.CC_STAT_TOP] - st[i, cv2.CC_STAT_HEIGHT])
                x, y, w, h = st[k, :4]
                img[cy0 + y - 1:cy0 + y + h + 1, cx0 + x - 1:cx0 + x + w + 1] = 255
                boxes.append((cx0 + x, cy0 + y, w, h))
        return boxes

    for ln in lines:
        ys, xs = _line_px(ln, s, gray.shape)
        ink = ink_all[ys, xs]
        if not ink.any():
            continue
        a, b = _ink_extent(ink)
        for frac in (0.3, 0.75):
            tx = int(a + (b - a) * frac + rng.integers(-20, 20))
            if kind == "char_missing" or kind.startswith("cut_"):
                n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
                big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.3 * (ln.size * s * 0.5) ** 2 * 0.2]
                if not big:
                    continue
                k = min(big, key=lambda i: abs(st[i, 0] + st[i, 2] / 2 - tx))
                x, y, w, h = st[k, :4]
                if kind == "char_missing":
                    m = cv2.dilate((lab == k).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    img[ys, xs][m] = 255
                    boxes.append((xs.start + x, ys.start + y, w, h))
                else:  # horizontal scratch across the glyph, so it breaks vertical stems
                    wpx = max(1, round(float(kind.split("_")[1]) * mm))
                    cy = y + h // 2 - wpx // 2
                    img[ys.start + cy:ys.start + cy + wpx, xs.start + x - 1:xs.start + x + w + 1] = 255
                    boxes.append((xs.start + x, ys.start + cy, w, wpx))
            else:
                d = float(kind.split("_")[1]) * mm
                r = max(1, round(d / 2))
                if kind.startswith("void_"):
                    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
                    cand = dist >= max(1.0, min(r, dist.max() * 0.8))  # thickest strokes
                else:  # spot: clear paper inside the line band, away from ink
                    clear = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
                    cand = clear >= r + 0.1 * mm
                    band = np.zeros_like(cand)
                    band[ink.any(axis=1).nonzero()[0].min():ink.any(axis=1).nonzero()[0].max() + 1] = True
                    cand &= band
                yy, xx = np.nonzero(cand)
                if yy.size == 0:
                    continue
                i = int(np.argmin(np.abs(xx - tx) + 0.5 * np.abs(yy - ink.shape[0] / 2)))
                cx, cy = xs.start + int(xx[i]), ys.start + int(yy[i])
                col = (255, 255, 255) if kind.startswith("void_") else (0, 0, 0)
                cv2.circle(img, (cx, cy), r, col, -1, lineType=cv2.LINE_AA)
                boxes.append((cx - r, cy - r, 2 * r + 1, 2 * r + 1))
    return boxes


def diff_boxes(clean: np.ndarray, bad: np.ndarray, lines: list[Line], dpi: int) -> list[tuple]:
    """Ground truth for text swaps: bbox of the pixel change in each line (hi-res px)."""
    s = dpi / PT_PER_IN
    d = (np.abs(clean.astype(np.int16) - bad.astype(np.int16)).max(axis=2) > 60)
    boxes = []
    for ln in lines:
        ys, xs = _line_px(ln, s, d.shape)
        yy, xx = np.nonzero(d[ys, xs])
        if yy.size:
            boxes.append((xs.start + int(xx.min()), ys.start + int(yy.min()),
                          int(xx.max() - xx.min()) + 1, int(yy.max() - yy.min()) + 1))
    return boxes


def simulate_print_scan(hi: np.ndarray, factor: int, seed: int, stretch_px: float) -> np.ndarray:
    """hi-res artwork -> scan at 1/factor resolution with paper stretch, skew, blur, tone, noise."""
    rng = np.random.default_rng(seed)
    h, w = hi.shape[:2]
    margin = 60 * factor
    canvas = np.full((h + 2 * margin, w + 2 * margin, 3), 250, np.uint8)
    canvas[margin:margin + h, margin:margin + w] = hi
    ch, cw = canvas.shape[:2]
    # Smooth non-rigid stretch: random coarse displacement grid, upsampled.
    amp = stretch_px * factor
    gx = cv2.resize(rng.uniform(-amp, amp, (4, 5)).astype(np.float32), (cw, ch), interpolation=cv2.INTER_CUBIC)
    gy = cv2.resize(rng.uniform(-amp, amp, (4, 5)).astype(np.float32), (cw, ch), interpolation=cv2.INTER_CUBIC)
    gx += np.arange(cw, dtype=np.float32)[None, :]
    gy += np.arange(ch, dtype=np.float32)[:, None]
    canvas = cv2.remap(canvas, gx, gy, cv2.INTER_LINEAR, borderValue=(250, 250, 250))
    del gx, gy
    M = cv2.getRotationMatrix2D((cw / 2, ch / 2), angle=float(rng.uniform(-0.6, 0.6)), scale=1.002)
    M[:, 2] += rng.uniform(-15, 15, 2) * factor
    canvas = cv2.warpAffine(canvas, M, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=(245, 245, 245))
    canvas = cv2.GaussianBlur(canvas, (0, 0), 0.5 * factor)  # ink spread + scanner optics
    out = cv2.resize(canvas, (cw // factor, ch // factor), interpolation=cv2.INTER_AREA)
    f = out.astype(np.float32) / 255.0
    f = np.power(f, 1.08) * np.array([0.97, 0.96, 0.93], np.float32) + 0.015
    f += rng.normal(0, 0.012, f.shape).astype(np.float32)
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def run_cli(ref: Path, scan: Path, out: Path, dpi: int, extra: list[str]) -> list[dict]:
    argv = [str(ref), str(scan), "-o", str(out), "--dpi", str(dpi), *extra]
    with contextlib.redirect_stderr(io.StringIO()):
        cli_main(argv)
    res = json.loads((out / "result.json").read_text(encoding="utf-8"))
    if res["status"] == "error":
        raise RuntimeError(f"{scan.name}: {res.get('error')}")
    # Whole-image diff regions and text-check flags both count as "flagged".
    return res["regions"] + res.get("text", {}).get("flags", [])


def _hit(box: tuple, regions: list[dict], pad: int = 3) -> bool:
    x, y, w, h = box
    return any(r["x"] - pad < x + w and x < r["x"] + r["w"] + pad and
               r["y"] - pad < y + h and y < r["y"] + r["h"] + pad for r in regions)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("bench_text"))
    ap.add_argument("--dpi", type=int, default=300, help="scan DPI")
    ap.add_argument("--stretch", type=float, default=1.5, help="max paper-stretch displacement, scan px")
    ap.add_argument("--kinds", nargs="*", default=KINDS)
    ap.add_argument("--fonts", type=Path, default=None)
    ap.add_argument("extra", nargs="*", help="extra printinspect CLI args (after --)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fonts = _font_dir(a.fonts)
    factor = 2
    hi_dpi = a.dpi * factor

    ref = a.out / "reference.pdf"
    lines = make_pdf(ref, fonts)
    clean_hi = rasterize(ref, hi_dpi)

    # Clean scan: every flagged region is a false alarm.
    scan = a.out / "scan_clean.tif"
    imwrite(scan, cv2.cvtColor(simulate_print_scan(clean_hi, factor, 0, a.stretch), cv2.COLOR_RGB2BGR))
    clean_regions = run_cli(ref, scan, a.out / "run_clean", a.dpi, a.extra)

    results: dict[str, dict] = {}
    false_alarms = len(clean_regions)
    for n, kind in enumerate(a.kinds, 1):
        if kind in SWAPS:
            bad_pdf = a.out / f"_{kind}.pdf"
            make_pdf(bad_pdf, fonts, swap=kind)
            bad = rasterize(bad_pdf, hi_dpi)
            bad_pdf.unlink()
            boxes = diff_boxes(clean_hi, bad, lines, hi_dpi)
        else:
            bad = clean_hi.copy()
            boxes = plant_raster(bad, lines, kind, hi_dpi, ref)
        # Ground truth in reference px at scan dpi; remember which line each box is on.
        gt = []
        for (x, y, w, h) in boxes:
            yc = (y + h / 2) / hi_dpi * PT_PER_IN
            ln = next(l for l in lines if l.rect.y0 - 3 <= yc <= l.rect.y1 + 3)
            gt.append({"lang": ln.lang, "size": ln.size,
                       "box": (int(x) // factor, int(y) // factor, max(1, int(w) // factor), max(1, int(h) // factor))})
        scan = a.out / f"scan_{kind}.tif"
        imwrite(scan, cv2.cvtColor(simulate_print_scan(bad, factor, n, a.stretch), cv2.COLOR_RGB2BGR))
        regions = run_cli(ref, scan, a.out / f"run_{kind}", a.dpi, a.extra)
        for g in gt:
            g["caught"] = _hit(g["box"], regions)
        false_alarms += sum(1 for r in regions
                            if not any(_hit(g["box"], [r], pad=round(a.dpi / 25.4)) for g in gt))  # >1 mm from any defect
        results[kind] = {"defects": gt, "regions": len(regions)}
        caught = sum(g["caught"] for g in gt)
        print(f"  {kind:<13} caught {caught:>2}/{len(gt):<2}", flush=True)

    # Table: kind x font size, "caught/planted" across languages.
    print(f"\nScan {a.dpi} dpi, CLI args: {' '.join(a.extra) or '(scanner defaults)'}")
    print(f"{'defect':<13}" + "".join(f"{str(s) + ' pt':>9}" for s in SIZES) + f"{'total':>9}   missed")
    tot_c = tot_n = 0
    for kind, r in results.items():
        cells = []
        for s in SIZES:
            g = [d for d in r["defects"] if d["size"] == s]
            cells.append(f"{sum(d['caught'] for d in g)}/{len(g)}" if g else "-")
        c, n = sum(d["caught"] for d in r["defects"]), len(r["defects"])
        tot_c, tot_n = tot_c + c, tot_n + n
        missed = sorted({f"{d['lang']}{d['size']}" for d in r["defects"] if not d["caught"]})
        print(f"{kind:<13}" + "".join(f"{x:>9}" for x in cells) + f"{f'{c}/{n}':>9}   {' '.join(missed)}")
    print(f"\nCaught {tot_c}/{tot_n} ({100 * tot_c / max(tot_n, 1):.1f}%), "
          f"false alarms: {false_alarms} (clean sheet: {len(clean_regions)})")
    (a.out / "summary.json").write_text(json.dumps(
        {"dpi": a.dpi, "args": a.extra, "caught": tot_c, "planted": tot_n, "false_alarms": false_alarms,
         "clean_false_alarms": len(clean_regions), "results": results}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
