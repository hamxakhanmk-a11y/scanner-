"""Find every up (copy of the one-carton design) on a scanned sheet.

Normalized cross-correlation of the design against the sheet at low resolution, for all
four orientations (ups are often imposed head-to-head, sometimes sideways). Peaks are
taken greedily with overlap suppression. A defective up still correlates strongly, so the
acceptance threshold is relative to the best match; the expected up count (if given) is
the check that no up was missed.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)

# cv2.rotate codes for "turn the sheet crop this many degrees clockwise to make it upright"
_UPRIGHT = {0: None, 90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}


@dataclass
class Up:
    index: int        # 1-based, row by row from the top left of the sheet
    x: int            # box on the sheet, full-res px
    y: int
    w: int
    h: int
    rotation: int     # how the up is printed on the sheet, degrees clockwise from upright
    score: float      # correlation with the design (0..1)

    def to_dict(self) -> dict:
        return asdict(self)


def _gray(rgb: np.ndarray, s: float) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (0, 0), 1.0)


def find_ups(design: np.ndarray, sheet: np.ndarray, max_side: int = 1600, min_score: float = 0.3,
             rel_score: float = 0.55) -> list[Up]:
    """Locate the design on the sheet. Both are RGB uint8 at the same DPI."""
    s = min(1.0, max_side / max(sheet.shape[:2]))
    sh = _gray(sheet, s)
    tmpl = _gray(design, s)
    cands = []  # (score, x, y, w, h, rot) in small px
    for rot in (0, 90, 180, 270):
        t = tmpl if rot == 0 else cv2.rotate(tmpl, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                                                    270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rot])
        th, tw = t.shape
        if th > sh.shape[0] or tw > sh.shape[1]:
            continue
        res = cv2.matchTemplate(sh, t, cv2.TM_CCOEFF_NORMED)
        # Local maxima at least half a carton apart.
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, tw // 2) | 1, max(3, th // 2) | 1))
        peaks = (res >= cv2.dilate(res, k)) & (res >= min_score)
        for y, x in zip(*np.nonzero(peaks)):
            cands.append((float(res[y, x]), int(x), int(y), tw, th, rot))
    if not cands:
        return []
    best = max(c[0] for c in cands)
    cands.sort(reverse=True)
    picked: list[tuple] = []
    for c in cands:
        if c[0] < max(min_score, rel_score * best):
            break
        _, x, y, w, h, _ = c
        if any(_iou((x, y, w, h), p[1:5]) > 0.2 for p in picked):
            continue
        picked.append(c)

    # Row-major order: group by row (centres within half a carton height), then left to right.
    picked.sort(key=lambda c: c[2] + c[4] / 2)
    rows: list[list[tuple]] = []
    for c in picked:
        if rows and abs((c[2] + c[4] / 2) - (rows[-1][0][2] + rows[-1][0][4] / 2)) < min(c[4], rows[-1][0][4]) / 2:
            rows[-1].append(c)
        else:
            rows.append([c])
    ordered = [c for r in rows for c in sorted(r, key=lambda c: c[1])]
    ups = [Up(i, round(x / s), round(y / s), round(w / s), round(h / s), rot, round(sc, 3))
           for i, (sc, x, y, w, h, rot) in enumerate(ordered, 1)]
    log.info("ups: found %d (scores %s)", len(ups), ", ".join(f"{u.score:.2f}" for u in ups))
    return ups


def _iou(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter)


def crop_up(sheet: np.ndarray, up: Up, margin_frac: float = 0.04) -> np.ndarray:
    """The up's area plus a margin (alignment refines it), turned upright."""
    m = max(40, round(margin_frac * max(up.w, up.h)))
    H, W = sheet.shape[:2]
    x0, y0 = max(0, up.x - m), max(0, up.y - m)
    x1, y1 = min(W, up.x + up.w + m), min(H, up.y + up.h + m)
    crop = sheet[y0:y1, x0:x1]
    code = _UPRIGHT[up.rotation]
    return crop.copy() if code is None else cv2.rotate(crop, code)
