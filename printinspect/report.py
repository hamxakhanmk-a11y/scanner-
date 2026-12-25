"""Heatmap rendering and result serialization."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .diff import Region
from .imageio import imwrite


def render_heatmap(ref_rgb: np.ndarray, de_map: np.ndarray, flag_mask: np.ndarray,
                   regions: list[Region], threshold_de: float, text_flags: list | None = None) -> np.ndarray:
    """Reference in light gray, ΔE as a colormap, flagged regions boxed and numbered.
    Text-check flags are boxed in magenta and labelled T<id>."""
    # Built in row strips: full-sheet float intermediates would be ~1 GB each.
    out = np.empty_like(ref_rgb)
    scale_de = 255.0 / (2.0 * threshold_de)
    for y in range(0, ref_rgb.shape[0], 512):
        sl = slice(y, y + 512)
        base = cv2.cvtColor(cv2.cvtColor(ref_rgb[sl], cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        base = (base // 2 + 127).astype(np.float32)  # wash out so the heat stands out
        de = de_map[sl]
        norm = np.clip(de * scale_de, 0, 255).astype(np.uint8)
        heat = cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB).astype(np.float32)
        # Alpha grows with ΔE; anything below ~half threshold stays mostly invisible.
        alpha = (np.clip(de / threshold_de, 0, 1).astype(np.float32) * 0.85)[..., None]
        out[sl] = (base * (1 - alpha) + heat * alpha).astype(np.uint8)

    contours, _ = cv2.findContours(flag_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scale = max(1, round(max(out.shape[:2]) / 1500))
    cv2.drawContours(out, contours, -1, (0, 200, 255), scale)
    pad = 4 * scale
    for r in regions:
        cv2.rectangle(out, (r.x - pad, r.y - pad), (r.x + r.w + pad, r.y + r.h + pad), (255, 0, 0), 2 * scale)
        cv2.putText(out, str(r.id), (r.x - pad, max(0, r.y - 2 * pad)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * scale, (255, 0, 0), 2 * scale, cv2.LINE_AA)
    for f in text_flags or []:
        cv2.rectangle(out, (f.x - pad, f.y - pad), (f.x + f.w + pad, f.y + f.h + pad), (220, 0, 220), 2 * scale)
        cv2.putText(out, f"T{f.id}", (f.x + f.w + pad, max(0, f.y - pad)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * scale, (220, 0, 220), 2 * scale, cv2.LINE_AA)
    return out


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_preview(path: Path, rgb: np.ndarray, max_side: int = 2400, quality: int = 88) -> None:
    """Downscaled JPEG for display (full-sheet PNGs are too large for a browser)."""
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    img = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])


def save_region_crops(out_dir: Path, ref_rgb: np.ndarray, scan_rgb: np.ndarray, regions: list,
                      max_regions: int = 100, size: int = 360, prefix: str = "region",
                      printed_at: dict[int, tuple[int, int]] | None = None) -> None:
    """For each region write crops/<prefix>_<id>.jpg: reference | aligned scan, region boxed.

    The scan side of a text flag is cut where its block was printed: the flag's own dx/dy, or
    printed_at (block index -> offset on this up) for flags checked against the combined print."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = ref_rgb.shape[:2]
    for r in regions[:max_regions]:
        half = max(60 if prefix == "text" else 80, round(max(r.w, r.h) * 0.75))
        cx, cy = r.x + r.w // 2, r.y + r.h // 2
        x0, y0 = max(0, cx - half), max(0, cy - half)
        x1, y1 = min(w, cx + half), min(h, cy + half)
        dx, dy = getattr(r, "dx", 0), getattr(r, "dy", 0)  # text flags know where their block was printed
        if getattr(r, "block", -1) >= 0 and printed_at is not None:
            dx, dy = printed_at.get(r.block, (dx, dy))
        panels = []
        for img, (sx, sy) in ((ref_rgb, (0, 0)), (scan_rgb, (dx, dy))):
            c = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
            a0, b0 = max(0, x0 + sx), max(0, y0 + sy)
            a1, b1 = min(w, x1 + sx), min(h, y1 + sy)
            if a1 > a0 and b1 > b0:
                c[b0 - y0 - sy:b1 - y0 - sy, a0 - x0 - sx:a1 - x0 - sx] = img[b0:b1, a0:a1]
            t = max(1, round((x1 - x0) / 150))
            cv2.rectangle(c, (r.x - x0 - 3 * t, r.y - y0 - 3 * t),
                          (r.x - x0 + r.w + 3 * t, r.y - y0 + r.h + 3 * t), (255, 0, 0), t)
            side = max(c.shape[:2])  # pad crops clipped by the image edge back to square
            c = cv2.copyMakeBorder(c, 0, side - c.shape[0], 0, side - c.shape[1], cv2.BORDER_CONSTANT,
                                   value=(255, 255, 255))
            s = size / side
            panels.append(cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC))
        ph = max(p.shape[0] for p in panels)
        panels = [cv2.copyMakeBorder(p, 0, ph - p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                  for p in panels]
        gap = np.full((ph, 8, 3), 255, np.uint8)
        tile = np.hstack([panels[0], gap, panels[1]])
        imwrite(out_dir / f"{prefix}_{r.id}.jpg", cv2.cvtColor(tile, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])


def save_sheet_overview(out_dir: Path, sheet_rgb: np.ndarray, ups: list[dict], max_side: int = 4000,
                        unrecognised: list[dict] | None = None) -> None:
    """Whole sheet, downscaled, with each up boxed (green pass / red fail) and numbered.
    Printed areas where no up was recognised are boxed in orange with a question mark.
    Written as heatmap.png + heatmap_preview.jpg so the job page shows it like a single up."""
    h, w = sheet_rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    img = cv2.resize(sheet_rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 \
        else sheet_rgb.copy()
    t = max(2, round(max(img.shape[:2]) / 500))
    for u in ups + [a | {"index": "?", "status": "unknown"} for a in unrecognised or []]:
        col = (0, 160, 60) if u["status"] == "pass" else (240, 140, 0) if u["status"] == "unknown" else (220, 0, 0)
        x0, y0 = round(u["x"] * s), round(u["y"] * s)
        x1, y1 = round((u["x"] + u["w"]) * s), round((u["y"] + u["h"]) * s)
        cv2.rectangle(img, (x0, y0), (x1, y1), col, t)
        label = f"{u['index']}" + ("" if u["status"] in ("pass", "unknown") else " FAIL" if u["status"] == "fail" else " ERROR")
        cv2.putText(img, label, (x0 + 3 * t, y0 + 12 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, col, t, cv2.LINE_AA)
    save_rgb_png = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    imwrite(out_dir / "heatmap.png", save_rgb_png)
    save_preview(out_dir / "heatmap_preview.jpg", img)
