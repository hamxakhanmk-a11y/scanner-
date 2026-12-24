"""Find every up (copy of the one-carton design) on a scanned sheet.

Normalized cross-correlation of the design against the sheet at low resolution, for all
four orientations (ups are often imposed head-to-head, sometimes sideways). Peaks are
taken greedily with overlap suppression. A defective up still correlates strongly, so the
acceptance threshold is relative to the best match; the expected up count (if given) is
the check that no up was missed.

Correlation needs the design and the sheet at the same scale, so survey() first measures the
sheet's real scale and tilt from matching features: a wrong DPI setting, a file without a stored
resolution or a phone photo would otherwise give one bogus match, facing the wrong way.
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


@dataclass
class Survey:
    """What the design's features say about the sheet, before any up is located."""
    scale: float      # sheet px per design px (1 = the DPI setting is right)
    tilt: float       # sheet's rotation from the nearest quarter turn, degrees clockwise (-45..45)
    support: int      # matching features the measurement rests on


def survey(design: np.ndarray, sheet: np.ndarray, mask: np.ndarray | None = None, max_side: int = 4000,
           min_support: int = 12) -> Survey | None:
    """Measure the design's scale and tilt on the sheet; None if too little of it is recognised.

    Every matching feature votes for the scale, direction and centre of the up it belongs to. Features
    of one real copy agree on all of them, chance matches don't."""
    if mask is not None:
        ys, xs = np.nonzero(mask)
        sl = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        design, mask = design[sl], mask[sl]

    def features(img: np.ndarray, side: int, n: int, m: np.ndarray | None = None) -> tuple[list, np.ndarray | None, float]:
        s = min(1.0, side / max(img.shape[:2]))
        g = _gray(img, s)
        if m is not None:
            m = cv2.resize(m, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        kp, d = cv2.SIFT_create(nfeatures=n).detectAndCompute(g, m)
        return kp, d, s

    kd, dd, sd = features(design, 1500, 6000, mask)
    ks, ds, ss = features(sheet, max_side, 40000)
    if dd is None or ds is None or len(kd) < 10 or len(ks) < 10:
        return None
    # Front and back panels often carry the same text, so a feature may fit two places in the design:
    # both vote, and only the right one agrees with the rest of its up.
    k = min(3, len(kd))
    pairs = []
    for ms in cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 48}).knnMatch(ds, dd, k=k):
        for i in range(min(2, len(ms) - 1)):
            if ms[i].distance < 0.8 * ms[-1].distance:
                pairs.append((ms[i].queryIdx, ms[i].trainIdx))
    if len(pairs) < min_support:
        return None
    S = np.float32([(*ks[q].pt, ks[q].size, ks[q].angle) for q, _ in pairs])
    D = np.float32([(*kd[t].pt, kd[t].size, kd[t].angle) for _, t in pairs])
    S[:, :3] /= ss
    D[:, :3] /= sd
    ratio, turn = S[:, 2] / D[:, 2], np.radians(S[:, 3] - D[:, 3])
    h, w = design.shape[:2]
    vx, vy = (w / 2 - D[:, 0]) * ratio, (h / 2 - D[:, 1]) * ratio
    cx = S[:, 0] + np.cos(turn) * vx - np.sin(turn) * vy
    cy = S[:, 1] + np.sin(turn) * vx + np.cos(turn) * vy
    cell = 0.25 * min(h, w) * ratio
    bins = np.stack([np.round(np.log2(ratio) / 0.25), np.round(turn / (np.pi / 6)) % 12,
                     np.round(cx / cell), np.round(cy / cell)], axis=1).astype(np.int64)
    _, inv, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    scales, tilts, weights = [], [], []
    for b in np.argsort(-counts)[:12]:  # the clearest copies; fit each one properly
        if counts[b] < max(5, 0.3 * counts.max()):
            break
        sel = inv == b
        A, inl = cv2.estimateAffinePartial2D(D[sel, :2], S[sel, :2], method=cv2.RANSAC,
                                             ransacReprojThreshold=4.0 / ss)
        n_in = 0 if A is None else int(inl.sum())
        if n_in < 5:
            continue
        scales.append(float(np.hypot(A[0, 0], A[1, 0])))
        ang = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
        tilts.append((ang + 45) % 90 - 45)
        weights.append(n_in)
    if sum(weights) < min_support:
        return None
    sv = Survey(float(np.median(scales)), float(np.median(tilts)), int(sum(weights)))
    log.info("survey: scale %.3f, tilt %.2f deg (%d features on %d copies)", sv.scale, sv.tilt, sv.support, len(scales))
    return sv


def straighten(sheet: np.ndarray, tilt: float) -> np.ndarray:
    """The sheet turned back by `tilt` degrees, on a canvas large enough to keep all of it."""
    h, w = sheet.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(np.ceil(w * c + h * s)), int(np.ceil(h * c + w * s))
    M[:, 2] += ((W - w) / 2, (H - h) / 2)
    return cv2.warpAffine(sheet, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))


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
    shapes = {}  # rotation -> the carton's own outline, so interlocking flaps don't count as overlap
    for rot, code in ((0, None), (90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
        full = m_small if m_small is not None else np.full(tmpl.shape, 255, np.uint8)
        shapes[rot] = (full if code is None else cv2.rotate(full, code)) > 0
    taken = np.zeros(sh.shape, bool)
    for c in cands:
        if c[0] < max(min_score, rel_score * best):
            break
        _, x, y, w, h, rot = c
        shape, area = shapes[rot], taken[y:y + h, x:x + w]
        if (area & shape).sum() > 0.2 * shape.sum():
            continue
        area |= shape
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


def crop_up(sheet: np.ndarray, up: Up, margin_frac: float = 0.04, min_margin: int = 40
            ) -> tuple[np.ndarray, tuple[int, int]]:
    """(crop, where the up's own top left corner is in it). The up's area plus a margin (alignment refines it, and printed content can sit outside the
    design's outline), turned upright."""
    m = max(min_margin, round(margin_frac * max(up.w, up.h)))
    H, W = sheet.shape[:2]
    x0, y0 = max(0, up.x - m), max(0, up.y - m)
    x1, y1 = min(W, up.x + up.w + m), min(H, up.y + up.h + m)
    crop = sheet[y0:y1, x0:x1]
    left, top, right, bottom = up.x - x0, up.y - y0, x1 - up.x - up.w, y1 - up.y - up.h
    corner = {0: (left, top), 90: (top, right), 180: (right, bottom), 270: (bottom, left)}[up.rotation]
    code = _UPRIGHT[up.rotation]
    return crop.copy() if code is None else cv2.rotate(crop, code), corner


def uncovered_print(sheet: np.ndarray, ups: list[Up], max_side: int = 1000, min_share: float = 0.3) -> list[dict]:
    """Printed areas about as large as an up where no up was recognised, as boxes on the sheet.

    Another design on the same sheet, or an up too badly printed to recognise: a person would ask
    about it, so it must not go unmentioned."""
    s = min(1.0, max_side / max(sheet.shape[:2]))
    small = cv2.resize(sheet, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else sheet
    ink = (small.min(axis=2) < 200).astype(np.uint8)
    for u in ups:
        pad = 0.03 * max(u.w, u.h)
        ink[max(0, int((u.y - pad) * s)):int(np.ceil((u.y + u.h + pad) * s)),
            max(0, int((u.x - pad) * s)):int(np.ceil((u.x + u.w + pad) * s))] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    w0, h0 = np.median([min(u.w, u.h) for u in ups]) * s, np.median([max(u.w, u.h) for u in ups]) * s
    out = []
    H, W = ink.shape
    for x, y, w, h, area in st[1:]:
        if w >= 0.95 * W and h >= 0.95 * H:  # the scanner's dark backing all around the sheet
            continue
        if area >= min_share * w0 * h0 and min(w, h) >= 0.5 * w0:  # not a colour bar or a shadow at the sheet edge
            out.append({"x": round(x / s), "y": round(y / s), "w": round(w / s), "h": round(h / s)})
    return out
