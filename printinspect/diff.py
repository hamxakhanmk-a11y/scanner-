"""Content-difference detection between reference and aligned scan.

Approach (pipeline step 5):
  1. Gaussian blur both images to suppress halftone dots / scanner noise.
  2. Photometric normalization: per-channel histogram matching of the scan
     onto the reference (cancels scanner tone curve / paper white).
  3. Convert to CIE Lab and compute a *tolerance-band* difference: each image
     is compared against the other's local min/max envelope (radius r), so
     residual misregistration of <= r px at edges does not trigger, while
     missing / extra / changed content does. Symmetric so thin missing
     strokes are caught as well as additions.
  4. Threshold (ΔE units) -> morphology -> connected components >= min area.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class DiffParams:
    blur_sigma: float = 1.5        # px; suppress halftone at 300 DPI
    tolerance_px: int = 2          # allowed residual misregistration
    threshold_de: float = 12.0     # ΔE (CIE76 on blurred Lab) to flag a pixel
    min_area_px: int = 40          # ignore blobs smaller than this
    border_px: int = 10            # ignore pixels this close to the scan edge
    group_px: int = 12             # merge flagged blobs closer than this into one region
    tone_match: bool = True        # learn PDF->print->scan colour mapping; off for PDF vs PDF


@dataclass
class Region:
    id: int
    x: int
    y: int
    w: int
    h: int
    area_px: int
    max_de: float
    mean_de: float
    centroid_x: float
    centroid_y: float
    x_mm: float
    y_mm: float
    w_mm: float
    h_mm: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DiffResult:
    de_map: np.ndarray         # float32 ΔE per pixel (0 outside valid area)
    flag_mask: np.ndarray      # uint8 0/255 after morphology + area filter
    regions: list[Region]


def match_histograms(src: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-channel monotonic LUT mapping src's distribution onto ref's (uint8)."""
    out = np.empty_like(src)
    m = mask > 0
    for c in range(src.shape[2]):
        s_hist = np.bincount(src[..., c][m], minlength=256).astype(np.float64)
        r_hist = np.bincount(ref[..., c][m], minlength=256).astype(np.float64)
        s_cdf = np.cumsum(s_hist) / max(s_hist.sum(), 1)
        r_cdf = np.cumsum(r_hist) / max(r_hist.sum(), 1)
        lut = np.interp(s_cdf, r_cdf, np.arange(256)).clip(0, 255).astype(np.uint8)
        out[..., c] = cv2.LUT(src[..., c], lut)
    return out


_CM_SHIFT = 3                      # colour map: 256 >> 3 = 32 bins per channel
_CM_BINS = 256 >> _CM_SHIFT


def fit_colour_map(ref: np.ndarray, scan: np.ndarray, mask: np.ndarray, max_samples: int = 3_000_000,
                   min_count: int = 25, flat_grad: int = 12) -> np.ndarray:
    """Learn how each reference colour appears in the scan (a 32^3 colour lookup table).

    Pipeline step 1 calls for converting the PDF through the press ICC profile; until we
    have that, this learns the PDF->print->scan colour transform from the sheet itself.
    Only flat areas are sampled (edges are colour mixtures and sensitive to misalignment),
    and defects are too small to move the per-colour averages. Returns per-bin RGB
    offsets (scan - ref), float32 (32^3, 3); empty bins are filled from neighbours.
    """
    gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    k = np.ones((5, 5), np.uint8)
    flat = (cv2.dilate(gray, k) - cv2.erode(gray, k)) < flat_grad
    del gray
    flat &= mask > 0
    step = max(1, int(np.ceil(np.sqrt(flat.size / max_samples))))
    sel = flat[::step, ::step]
    r = ref[::step, ::step][sel].astype(np.int32)
    sc = scan[::step, ::step][sel].astype(np.float32)
    del flat, sel
    b = ((r[:, 0] >> _CM_SHIFT) * _CM_BINS + (r[:, 1] >> _CM_SHIFT)) * _CM_BINS + (r[:, 2] >> _CM_SHIFT)
    n = _CM_BINS ** 3
    counts = np.bincount(b, minlength=n).astype(np.float32)
    diff = sc - r.astype(np.float32)
    table = np.stack([np.bincount(b, weights=diff[:, c], minlength=n) for c in range(3)], axis=1).astype(np.float32)
    known = counts >= min_count
    table[known] /= counts[known, None]
    table[~known] = 0

    # Fill unseen colours from the average of known neighbours (grow outward), then global.
    cube = table.reshape(_CM_BINS, _CM_BINS, _CM_BINS, 3)
    have = known.reshape(_CM_BINS, _CM_BINS, _CM_BINS)
    for _ in range(_CM_BINS):
        if have.all():
            break
        acc = np.zeros_like(cube)
        cnt = np.zeros(have.shape, np.float32)
        for axis in range(3):
            for shift in (-1, 1):
                rolled = np.roll(have, shift, axis=axis)
                # don't wrap around the cube edges
                edge = [slice(None)] * 3
                edge[axis] = 0 if shift == 1 else -1
                rolled[tuple(edge)] = False
                acc += np.where(rolled[..., None], np.roll(cube, shift, axis=axis), 0)
                cnt += rolled
        grow = (~have) & (cnt > 0)
        cube[grow] = acc[grow] / cnt[grow, None]
        have = have | grow
    if not have.all():
        cube[~have] = np.median(diff, axis=0) if len(diff) else 0
    return cube.reshape(n, 3)


def apply_colour_map(img: np.ndarray, table: np.ndarray, chunk_rows: int = 512) -> np.ndarray:
    """img + table[colour bin], uint8; processed in row chunks to bound memory."""
    out = np.empty_like(img)
    for y in range(0, img.shape[0], chunk_rows):
        c = img[y:y + chunk_rows]
        q = c >> _CM_SHIFT
        idx = (q[..., 0].astype(np.int32) * _CM_BINS + q[..., 1]) * _CM_BINS + q[..., 2]
        out[y:y + chunk_rows] = np.clip(c + table[idx], 0, 255).astype(np.uint8)
    return out


def _to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    f = rgb_u8.astype(np.float32)
    f *= 1.0 / 255.0
    return cv2.cvtColor(f, cv2.COLOR_RGB2Lab)  # float32, L 0..100


def _band_excess(a: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray) -> np.ndarray:
    """Per-channel amount by which a falls outside [b_lo, b_hi] (float32)."""
    return np.maximum(a - b_hi, 0) + np.maximum(b_lo - a, 0)


def tolerance_de(ref_lab: np.ndarray, scan_lab: np.ndarray, r: int) -> np.ndarray:
    """Symmetric tolerance-band ΔE. Works one Lab channel at a time to bound memory
    (full-sheet Lab images are ~1 GB each; whole-image envelopes would add 4 more)."""
    if r <= 0:
        d = ref_lab - scan_lab
        return np.sqrt((d * d).sum(axis=2, dtype=np.float32))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    d1 = np.zeros(ref_lab.shape[:2], np.float32)  # scan vs reference envelope
    d2 = np.zeros_like(d1)                         # reference vs scan envelope
    for c in range(3):
        a, b = np.ascontiguousarray(ref_lab[..., c]), np.ascontiguousarray(scan_lab[..., c])
        for x, y, acc in ((b, a, d1), (a, b, d2)):
            e = _band_excess(x, cv2.erode(y, k), cv2.dilate(y, k))
            e *= e
            acc += e
            del e
        del a, b
    np.sqrt(d1, out=d1)
    np.sqrt(d2, out=d2)
    return np.maximum(d1, d2, out=d1)


def detect(ref_rgb: np.ndarray, scan_rgb: np.ndarray, valid_mask: np.ndarray,
           params: DiffParams, dpi: int, ignore_mask: np.ndarray | None = None) -> DiffResult:
    p = params
    valid = valid_mask
    if p.border_px > 0:
        b = p.border_px
        valid = cv2.erode(valid, np.ones((2 * b + 1,) * 2, np.uint8))
        # Also ignore the reference page's own edge: artwork touching the trim edge
        # meets the other file's margin there after sub-pixel alignment.
        valid[:b], valid[-b:], valid[:, :b], valid[:, -b:] = 0, 0, 0, 0
    if ignore_mask is not None:
        valid = cv2.bitwise_and(valid, cv2.bitwise_not(ignore_mask))

    ksize = (0, 0)
    ref_b = cv2.GaussianBlur(ref_rgb, ksize, p.blur_sigma) if p.blur_sigma > 0 else ref_rgb
    scan_b = cv2.GaussianBlur(scan_rgb, ksize, p.blur_sigma) if p.blur_sigma > 0 else scan_rgb
    if p.tone_match:
        # Render the reference the way this press + scanner reproduces each colour.
        ref_b = apply_colour_map(ref_b, fit_colour_map(ref_b, scan_b, valid))

    ref_lab = _to_lab(ref_b)
    del ref_b
    scan_lab = _to_lab(scan_b)
    del scan_b
    de = tolerance_de(ref_lab, scan_lab, p.tolerance_px)
    del ref_lab, scan_lab
    de[valid == 0] = 0

    flag = np.where(de > p.threshold_de, 255, 0).astype(np.uint8)
    flag = cv2.morphologyEx(flag, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    flag = cv2.morphologyEx(flag, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # Drop specks below min area, then group what survives by proximity.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(flag, connectivity=8)
    flag = np.where((stats[:, cv2.CC_STAT_AREA] >= p.min_area_px)[labels] & (labels > 0), 255, 0).astype(np.uint8)
    del labels
    grouping = flag
    if p.group_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p.group_px + 1,) * 2)
        grouping = cv2.dilate(flag, k)
    n, labels = cv2.connectedComponents(grouping, connectivity=8)
    del grouping
    labels[flag == 0] = 0  # regions consist of flagged pixels only

    px_to_mm = 25.4 / dpi
    regions: list[Region] = []
    ys, xs = np.nonzero(labels)
    lab = labels[ys, xs]
    vals_all = de[ys, xs]
    del labels
    order = np.argsort(lab, kind="stable")
    lab, ys, xs, vals_all = lab[order], ys[order], xs[order], vals_all[order]
    splits = np.flatnonzero(np.diff(lab)) + 1
    for yy, xx, vals in zip(np.split(ys, splits), np.split(xs, splits), np.split(vals_all, splits)):
        if yy.size == 0:
            continue
        x, y = int(xx.min()), int(yy.min())
        w, h = int(xx.max()) - x + 1, int(yy.max()) - y + 1
        regions.append(Region(
            id=0, x=x, y=y, w=w, h=h, area_px=int(yy.size),
            max_de=round(float(vals.max()), 2), mean_de=round(float(vals.mean()), 2),
            centroid_x=round(float(xx.mean()), 1), centroid_y=round(float(yy.mean()), 1),
            x_mm=round(x * px_to_mm, 2), y_mm=round(y * px_to_mm, 2),
            w_mm=round(w * px_to_mm, 2), h_mm=round(h * px_to_mm, 2),
        ))

    # Most severe first, ids follow that order.
    regions.sort(key=lambda r: (r.max_de * r.area_px), reverse=True)
    for idx, r in enumerate(regions, 1):
        r.id = idx
    return DiffResult(de, flag, regions)
