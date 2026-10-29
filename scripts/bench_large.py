"""Worst-case memory/timing benchmark: a full 36 x 25 in sheet at 300 DPI (~81 MP).

Tiles the sample up 6 x 5 across the sheet, simulates a scan with one defect,
then runs the CLI in a fresh process (so generator memory doesn't count).

Usage: python scripts/bench_large.py [--out bench] [--dpi 300]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import pymupdf  # noqa: E402

import make_sample as ms  # noqa: E402
from printinspect.imageio import rasterize_pdf  # noqa: E402

SHEET_W_IN, SHEET_H_IN = 36.0, 25.0
COLS, ROWS = 6, 5


def make_sheet(path: Path, defect_at: tuple[int, int] | None) -> None:
    up_w, up_h = ms.W_IN * 72, ms.H_IN * 72
    doc = pymupdf.open()
    page = doc.new_page(width=SHEET_W_IN * 72, height=SHEET_H_IN * 72)
    for r in range(ROWS):
        for c in range(COLS):
            sub = pymupdf.open()
            sp = sub.new_page(width=up_w, height=up_h)
            ms._draw(sp, defects=(defect_at == (r, c)))
            rect = pymupdf.Rect(c * up_w, r * (up_h + 4), (c + 1) * up_w, r * (up_h + 4) + up_h)
            page.show_pdf_page(rect, sub, 0)
            sub.close()
    doc.save(path)
    doc.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("bench"))
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ref_pdf, art_pdf, scan = a.out / "sheet_reference.pdf", a.out / "_sheet_defects.pdf", a.out / "sheet_scan.tif"
    if not scan.exists():
        make_sheet(ref_pdf, None)
        make_sheet(art_pdf, (2, 3))
        rgb = rasterize_pdf(art_pdf, a.dpi)
        cv2.imwrite(str(scan), cv2.cvtColor(ms.simulate_scan(rgb, 3), cv2.COLOR_RGB2BGR))
        del rgb
        art_pdf.unlink()

    run_dir = a.out / "run"
    subprocess.run([sys.executable, "-m", "printinspect", str(ref_pdf), str(scan), "-o", str(run_dir),
                    "--dpi", str(a.dpi)], cwd=ROOT)
    m = json.loads((run_dir / "result.json").read_text())
    print(json.dumps({"status": m["status"], "regions": m.get("region_count"), **m["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
