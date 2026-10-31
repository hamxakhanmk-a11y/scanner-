"""Plant defects into a real sheet scan and measure what the sheet check catches.

Simulated scans are too clean to set thresholds on. This edits a copy of a real scan, so the
defects sit on real paper, ink and scanner noise:
  one-up faults  on a single up, in many blocks: erased period, erased character, ink spots, voids
  plate faults   the same erased period / character on every up (a wrong plate)
It runs the normal CLI at maximum sensitivity once, then evaluates the flags at several
thresholds, so each threshold's catches and false alarms come from the same run.

Usage: python scripts/bench_real.py DESIGN.pdf SHEET.tif --ups 15 --dpi 300 --out bench_real
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from printinspect.align import align  # noqa: E402
from printinspect.cli import main as cli_main  # noqa: E402
from printinspect.imageio import dieline_mask, imwrite, load_scan, rasterize_pdf  # noqa: E402
from printinspect.text import blocks_from_design  # noqa: E402
from printinspect.ups import carton_mask, crop_up, find_ups  # noqa: E402


def to_sheet(up, pts_crop: np.ndarray, sheet_shape) -> np.ndarray:
    """Crop coordinates (upright) -> sheet coordinates. Mirrors ups.crop_up."""
    m = max(40, round(0.04 * max(up.w, up.h)))
    H, W = sheet_shape[:2]
    x0, y0 = max(0, up.x - m), max(0, up.y - m)
    x1, y1 = min(W, up.x + up.w + m), min(H, up.y + up.h + m)
    cw, ch = x1 - x0, y1 - y0
    out = pts_crop.astype(np.float64).copy()
    if up.rotation == 180:
        out[:, 0], out[:, 1] = cw - 1 - pts_crop[:, 0], ch - 1 - pts_crop[:, 1]
    elif up.rotation == 90:  # crop was turned counter-clockwise to upright
        out[:, 0], out[:, 1] = cw - 1 - pts_crop[:, 1], pts_crop[:, 0]
    elif up.rotation == 270:
        out[:, 0], out[:, 1] = pts_crop[:, 1], ch - 1 - pts_crop[:, 0]
    out[:, 0] += x0
    out[:, 1] += y0
    return out


def plant(sheet, up, H_inv, kind: str, px: float, py: float, w: float, h: float) -> None:
    """Change the sheet at design-frame box (px, py, w, h) on this up."""
    corners = np.float32([[px, py], [px + w, py], [px + w, py + h], [px, py + h]])[None]
    crop_pts = cv2.perspectiveTransform(corners, H_inv)[0]
    pts = to_sheet(up, crop_pts, sheet.shape).round().astype(np.int32)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0) + 1
    r = 6
    around = sheet[max(0, y0 - r):y1 + r, max(0, x0 - r):x1 + r].reshape(-1, 3)
    gray = around.sum(axis=1)
    if kind in ("erase", "void"):  # fill with the paper / background colour next to it
        col = np.median(around[gray >= np.percentile(gray, 70)], axis=0)
    else:  # ink
        col = np.median(around[gray <= np.percentile(gray, 3)], axis=0) * 0.3
    col = [int(c) for c in col]
    if kind == "erase":
        sheet[y0 - 1:y1 + 1, x0 - 1:x1 + 1] = col
    else:
        cv2.circle(sheet, ((x0 + x1) // 2, (y0 + y1) // 2), max(1, round(w / 2)), col, -1, cv2.LINE_AA)


def choose(design, carton, ignore, dpi, rng):
    """Targets in the design frame, one per block: its smallest character-like piece, a mid one."""
    blocks = blocks_from_design(design, carton, ignore, dpi, [])
    s = dpi / 72.0
    gray = cv2.cvtColor(design, cv2.COLOR_RGB2GRAY)
    bg = cv2.medianBlur(gray, 51)
    ink = (cv2.absdiff(gray, bg) > 35).astype(np.uint8)
    out = []
    for b in blocks:
        x, y = int(b.bbox[0] * s), int(b.bbox[1] * s)
        w, h = int((b.bbox[2] - b.bbox[0]) * s), int((b.bbox[3] - b.bbox[1]) * s)
        if w > 700 or h > 300 or h < 8:
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats(ink[y:y + h, x:x + w], connectivity=8)
        parts = [tuple(int(v) for v in st[i, :5]) for i in range(1, n) if st[i, 4] >= 4]
        if len(parts) < 2:
            continue
        dots = [p for p in parts if p[4] <= 80 and max(p[2], p[3]) <= 12]
        glyphs = [p for p in parts if 60 < p[4] <= 500 and p[3] <= 45]
        out.append({"x": x, "y": y, "w": w, "h": h,
                    "dot": dots[int(rng.integers(len(dots)))] if dots else None,
                    "glyph": glyphs[int(rng.integers(len(glyphs)))] if glyphs else None})
    return out


def locate(warped, design, t):
    """Where this block really is on this up (it may be printed away from the design position)."""
    R = 36
    x, y, w, h = t["x"], t["y"], t["w"], t["h"]
    crop = design[y:y + h, x:x + w].reshape(-1, 3)
    c = int(np.argmax(np.percentile(crop, 97, axis=0) - np.percentile(crop, 3, axis=0)))
    tmpl = design[y:y + h, x:x + w, c].astype(np.float32)
    area = warped[max(0, y - R):y + h + R, max(0, x - R):x + w + R, c].astype(np.float32)
    if tmpl.std() < 3 or area.shape[0] < h or area.shape[1] < w:
        return None
    res = cv2.matchTemplate(area, tmpl, cv2.TM_CCOEFF_NORMED)
    _, corr, _, loc = cv2.minMaxLoc(res)
    return (loc[0] - min(R, x), loc[1] - min(R, y)) if corr > 0.5 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("design", type=Path)
    ap.add_argument("sheet", type=Path)
    ap.add_argument("--ups", type=int, required=True)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("bench_real"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    design = rasterize_pdf(a.design, a.dpi)
    sheet = load_scan(a.sheet)
    carton = carton_mask(design)
    ignore = cv2.bitwise_or(cv2.bitwise_not(carton), dieline_mask(a.design, design.shape[:2], a.dpi))
    ups = find_ups(design, sheet, carton)
    rng = np.random.default_rng(a.seed)
    targets = choose(design, carton, ignore, a.dpi, rng)
    rng.shuffle(targets)
    print(f"{len(ups)} ups, {len(targets)} usable blocks")
    aligned = {}
    for u in ups:
        al = align(design, crop_up(sheet, u), ref_mask=carton, rigid=True)
        aligned[u.index] = (np.linalg.inv(al.homography), al.warped)

    # Half the blocks carry one-up faults on a middle up, the other half plate faults on all ups.
    one_up = ups[len(ups) // 2]
    half = len(targets) // 2
    planted = []
    kinds = [("dot", "erase", "dot"), ("glyph", "erase", "char"), ("spot", "ink", "spot 0.2mm"),
             ("spot3", "ink", "spot 0.3mm"), ("void", "void", "void 0.2mm")]
    for i, t in enumerate(targets[:half]):
        part, how, name = kinds[i % len(kinds)]
        H_inv, warped = aligned[one_up.index]
        off = locate(warped, design, t)
        if off is None:
            continue
        if part in ("dot", "glyph"):
            p = t[part]
            if p is None:
                continue
            box = (t["x"] + p[0], t["y"] + p[1], p[2], p[3])
        else:  # 0.2 / 0.3 mm dot: a spot beside the first character, a void in a thick stroke
            d = 2.4 * a.dpi / 300 if part != "spot3" else 3.5 * a.dpi / 300
            p = t["glyph"] or t["dot"]
            if p is None:
                continue
            box = (t["x"] + p[0] + p[2] / 2 - d / 2, t["y"] + p[1] + (p[3] / 2 - d / 2 if how == "void" else -d - 2), d, d)
        px, py = box[0] + off[0], box[1] + off[1]
        plant(sheet, one_up, H_inv, how, px, py, box[2], box[3])
        planted.append({"scope": "one up", "kind": name, "up": one_up.index, "x": box[0], "y": box[1], "w": box[2], "h": box[3]})
    for i, t in enumerate(targets[half:]):
        part, name = (("dot", "dot"), ("glyph", "char"))[i % 2]
        p = t[part]
        if p is None:
            continue
        box = (t["x"] + p[0], t["y"] + p[1], p[2], p[3])
        n = 0
        for u in ups:
            H_inv, warped = aligned[u.index]
            off = locate(warped, design, t)
            if off is not None:
                plant(sheet, u, H_inv, "erase", box[0] + off[0], box[1] + off[1], box[2], box[3])
                n += 1
        if n == len(ups):
            planted.append({"scope": "all ups", "kind": name, "up": 0, "x": box[0], "y": box[1], "w": box[2], "h": box[3]})
    print(f"planted {len(planted)}")
    scan = a.out / "planted.tif"
    imwrite(scan, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    (a.out / "planted.json").write_text(json.dumps(planted, indent=1), encoding="utf-8")

    run = a.out / "run"
    with contextlib.redirect_stderr(io.StringIO()):
        cli_main([str(a.design), str(scan), "-o", str(run), "--sheet", "--ups", str(a.ups), "--dpi", str(a.dpi),
                  "--up-mass", "1.0", "--text-mass", "0.4", "--save-crops"])
    res = json.loads((run / "result.json").read_text(encoding="utf-8"))
    flags = res["text"]["flags"]
    pad = 8 * a.dpi / 300

    def hits(p, f) -> bool:
        return (f["x"] - pad < p["x"] + p["w"] and p["x"] - pad < f["x"] + f["w"] and
                f["y"] - pad < p["y"] + p["h"] and p["y"] - pad < f["y"] + f["h"])

    def best(p) -> float:
        cand = [f["mass"] if f["kind"] != "word mismatch" else 99.0 for f in flags
                if f["up"] == p["up"] and hits(p, f)]
        return max(cand, default=0.0)

    for p in planted:
        p["score"] = best(p)

    def table(scope, thresholds, up_filter):
        pl = [p for p in planted if p["scope"] == scope]
        names = sorted({p["kind"] for p in pl})
        print(f"\n{scope}: caught per kind at each threshold; false = flags not on a planted defect")
        print(f"{'threshold':>10}" + "".join(f"{n:>13}" for n in names) + f"{'false':>9}")
        for th in thresholds:
            cells = [f"{sum(p['score'] >= th for p in pl if p['kind'] == n)}/{sum(p['kind'] == n for p in pl)}" for n in names]
            fa = sum(1 for f in flags if up_filter(f) and (f["mass"] >= th or f["kind"] == "word mismatch")
                     and not any(p["up"] == f["up"] and hits(p, f) for p in pl))
            print(f"{th:>10}" + "".join(f"{c:>13}" for c in cells) + f"{fa:>9}")

    table("one up", [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0], lambda f: f["up"] != 0)
    table("all ups", [0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0], lambda f: f["up"] == 0)
    missed = [p for p in planted if p["score"] == 0]
    print("\nnever flagged:", [(p["scope"], p["kind"], round(p["x"]), round(p["y"])) for p in missed][:25])
    (a.out / "scores.json").write_text(json.dumps(planted, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
