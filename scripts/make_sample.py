"""Generate a synthetic reference PDF and simulated scans for testing.

Creates in <out>/:
  reference.pdf      carton-like artwork (one up)
  scan_clean.tif     the same artwork "scanned": rotated, scaled, shifted, tone-shifted, noisy
  scan_defects.tif   same, but printed from artwork with known defects
  defects.json       ground-truth defect boxes in reference pixel coords (at --dpi);
                     kind "content" = expected from PDF diff, "color" = later milestone

Usage: python scripts/make_sample.py [--out samples] [--dpi 300]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import pymupdf  # noqa: E402

from printinspect.imageio import rasterize_pdf  # noqa: E402

PT_PER_IN = 72
W_IN, H_IN = 6.0, 4.5   # one up


def _draw(page: pymupdf.Page, defects: bool) -> list[dict]:
    """Draw artwork; return defect boxes in points (only meaningful if defects=True)."""
    boxes: list[dict] = []
    W, H = page.rect.width, page.rect.height

    def box(name: str, r: pymupdf.Rect, kind: str = "content") -> None:
        boxes.append({"name": name, "kind": kind, "x0": r.x0, "y0": r.y0, "x1": r.x1, "y1": r.y1})

    # Background panels (flat solids)
    page.draw_rect(pymupdf.Rect(0, 0, W, 70), color=None, fill=(0.05, 0.25, 0.55))
    panel_color = (0.85, 0.15, 0.2)
    if defects:
        panel_color = (0.78, 0.22, 0.2)  # colour shift on the red panel
        # Not expected from the PDF diff (histogram matching absorbs it); the
        # colour check against the golden OK sheet (pipeline step 8) covers this.
        box("panel_color_shift", pymupdf.Rect(20, 250, 200, 310), kind="color")
    page.draw_rect(pymupdf.Rect(20, 250, 200, 310), color=None, fill=panel_color)
    page.draw_rect(pymupdf.Rect(220, 250, 410, 310), color=None, fill=(0.95, 0.75, 0.1))

    page.insert_text((24, 48), "SUPREME BISCUITS", fontsize=28, fontname="hebo", color=(1, 1, 1))

    title = "Chocolate Cream Sandwich" if not defects else "Chocolate Craem Sandwich"
    page.insert_text((24, 105), title, fontsize=18, fontname="hebo", color=(0.1, 0.1, 0.1))
    if defects:
        box("misspelling_title", pymupdf.Rect(24, 88, 260, 110))

    ingredients = ("Ingredients: Wheat flour, sugar, edible vegetable oil, cocoa solids (4%), "
                   "invert syrup, milk solids, raising agents, emulsifier, salt.")
    y = 130
    for line in [ingredients[:70], ingredients[70:]]:
        page.insert_text((24, y), line, fontsize=7, fontname="helv", color=(0, 0, 0))
        y += 10

    net = "Net Wt. 120 g" if not defects else "Net Wt. 150 g"
    page.insert_text((24, 175), net, fontsize=10, fontname="hebo", color=(0, 0, 0))
    if defects:
        box("wrong_net_weight", pymupdf.Rect(24, 164, 110, 178))

    # Tiny 5pt legal text
    legal = "Mfd. by Supreme Foods Pvt Ltd, Lahore. Batch / Exp: see flap. Store in a cool dry place."
    page.insert_text((24, 200), legal, fontsize=5, fontname="helv", color=(0.2, 0.2, 0.2))

    # Barcode-ish bars
    rng = np.random.default_rng(7)
    x = 300.0
    widths = rng.integers(1, 4, size=40)
    for i, wdt in enumerate(widths):
        if i % 2 == 0:
            if defects and i == 18:
                box("missing_bar", pymupdf.Rect(x - 2, 120, x + wdt + 2, 200))
            else:
                page.draw_rect(pymupdf.Rect(x, 120, x + wdt, 200), color=None, fill=(0, 0, 0))
        x += float(wdt)

    # Logo circle; defect adds a stray mark next to it
    page.draw_circle((380, 50), 15, color=None, fill=(1, 1, 1))
    if defects:
        page.draw_circle((150, 225), 4, color=None, fill=(0.1, 0.1, 0.1))
        box("stray_mark", pymupdf.Rect(145, 220, 155, 230))
    return boxes


def make_pdf(path: Path, defects: bool) -> list[dict]:
    doc = pymupdf.open()
    page = doc.new_page(width=W_IN * PT_PER_IN, height=H_IN * PT_PER_IN)
    boxes = _draw(page, defects)
    doc.save(path)
    doc.close()
    return boxes


def simulate_scan(rgb: np.ndarray, seed: int) -> np.ndarray:
    """Apply scanner-like distortions: margin, rotation/scale/shift, tone, blur, noise."""
    rng = np.random.default_rng(seed)
    h, w = rgb.shape[:2]
    margin = 80
    canvas = np.full((h + 2 * margin, w + 2 * margin, 3), 250, np.uint8)  # scanner bed / paper
    canvas[margin:margin + h, margin:margin + w] = rgb

    ch, cw = canvas.shape[:2]
    M = cv2.getRotationMatrix2D((cw / 2, ch / 2), angle=0.8, scale=1.004)
    M[:, 2] += (13.4, -7.7)
    out = cv2.warpAffine(canvas, M, (cw, ch), flags=cv2.INTER_CUBIC, borderValue=(245, 245, 245))

    # Scanner tone curve: slight gamma + paper tint
    f = out.astype(np.float32) / 255.0
    f = np.power(f, 1.08) * np.array([0.97, 0.96, 0.93], np.float32) + 0.015
    f = cv2.GaussianBlur(f, (0, 0), 0.8)
    f += rng.normal(0, 0.012, f.shape).astype(np.float32)
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("samples"))
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    make_pdf(a.out / "reference.pdf", defects=False)
    boxes = make_pdf(a.out / "_defects_artwork.pdf", defects=True)

    s = a.dpi / PT_PER_IN
    gt = [{"name": b["name"], "kind": b["kind"], "x": round(b["x0"] * s), "y": round(b["y0"] * s),
           "w": round((b["x1"] - b["x0"]) * s), "h": round((b["y1"] - b["y0"]) * s)} for b in boxes]
    (a.out / "defects.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")

    for name, pdf, seed in (("scan_clean.tif", "reference.pdf", 1), ("scan_defects.tif", "_defects_artwork.pdf", 2)):
        rgb = rasterize_pdf(a.out / pdf, a.dpi)
        cv2.imwrite(str(a.out / name), cv2.cvtColor(simulate_scan(rgb, seed), cv2.COLOR_RGB2BGR))
    (a.out / "_defects_artwork.pdf").unlink()
    print(f"wrote samples to {a.out.resolve()}")


if __name__ == "__main__":
    main()
