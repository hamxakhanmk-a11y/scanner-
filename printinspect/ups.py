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


def carton_mask(design: np.ndarray, min_share: float = 0.25) -> np.ndarray | None:
    """uint8 0/255 mask of the carton on the design page, or None if there is no clear one.

    Prepress pages carry a colour table, size table and white space around the artwork.
    The carton is the largest connected printed shape (holes filled). It only counts when it
    dominates the printed area of the page, so artwork made of separate pieces is never
    silently cut down to one piece."""
    ink = (design.min(axis=2) < 235).astype(np.uint8)
    ys, xs = np.nonzero(ink)
    if ys.size == 0:
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    contours, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(ink.shape, np.uint8)
    cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
    page_ink = (int(xs.max()) - int(xs.min()) + 1) * (int(ys.max()) - int(ys.min()) + 1)
    if cv2.countNonZero(mask) < min_share * page_ink:
        return None
    return mask


def find_ups(design: np.ndarray, sheet: np.ndarray, mask: np.ndarray | None = None, max_side: int = 1600,
             min_score: float = 0.2, rel_score: float = 0.55) -> list[Up]:
    """Locate the design on the sheet. Both are RGB uint8 at the same DPI.

    With a carton mask only the carton's own shape is correlated, so neighbouring ups whose
    flaps nest into its empty corners don't count against it."""
    s = min(1.0, max_side / max(sheet.shape[:2]))
    sh = _gray(sheet, s)
    if mask is not None:
        ys, xs = np.nonzero(mask)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        design, mask = design[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    tmpl = _gray(design, s)
    m_small = None
    if mask is not None:
        m_small = cv2.resize(mask, (tmpl.shape[1], tmpl.shape[0]), interpolation=cv2.INTER_AREA)
        m_small = np.where(m_small > 200, 255, 0).astype(np.uint8)
    cands = []  # (score, x, y, w, h, rot) in small px
    for rot in (0, 90, 180, 270):
        code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)
        t = tmpl if code is None else cv2.rotate(tmpl, code)
        mk = m_small if code is None or m_small is None else cv2.rotate(m_small, code)
        th, tw = t.shape
        if th > sh.shape[0] or tw > sh.shape[1]:
            continue
        res = cv2.matchTemplate(sh, t, cv2.TM_CCOEFF_NORMED, mask=mk)
        res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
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


def crop_up(sheet: np.ndarray, up: Up, margin_frac: float = 0.04, min_margin: int = 40) -> np.ndarray:
    """The up's area plus a margin (alignment refines it, and printed content can sit outside the
    design's outline), turned upright."""
    m = max(min_margin, round(margin_frac * max(up.w, up.h)))
    H, W = sheet.shape[:2]
    x0, y0 = max(0, up.x - m), max(0, up.y - m)
    x1, y1 = min(W, up.x + up.w + m), min(H, up.y + up.h + m)
    crop = sheet[y0:y1, x0:x1]
    code = _UPRIGHT[up.rotation]
    return crop.copy() if code is None else cv2.rotate(crop, code)
