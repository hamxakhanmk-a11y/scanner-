"""Register a scan onto the reference frame.

Coarse: SIFT features + RANSAC homography on downscaled grayscale.
Fine:   ECC homography refinement on a medium-resolution pyramid level.
The composed homography is applied once at full resolution.
Local (optional): per-tile phase-correlation shifts, smoothly interpolated, for non-rigid
        deformation (paper stretch, board that isn't flat, lens distortion).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


class AlignmentError(RuntimeError):
    pass


@dataclass
class AlignResult:
    warped: np.ndarray          # scan warped into reference frame, RGB uint8
    valid_mask: np.ndarray      # uint8 0/255, pixels covered by the scan
    homography: np.ndarray      # 3x3 float64, maps scan px -> reference px
    coarse_inliers: int
    ecc_score: float | None
    local_max_px: float | None = None  # largest local correction applied
    turned: int = 0             # quarter turns found relative to `guess`, degrees clockwise


def _gray_small(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if s < 1.0:
        gray = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return gray, s


def _scale_h(H: np.ndarray, s_src: float, s_dst: float) -> np.ndarray:
    """Convert a homography computed between scaled images to full-res pixels."""
    S_src = np.diag([s_src, s_src, 1.0])
    S_dst_inv = np.diag([1.0 / s_dst, 1.0 / s_dst, 1.0])
    return S_dst_inv @ H @ S_src


def coarse_homography(ref: np.ndarray, scan: np.ndarray, max_side: int = 2000,
                      ref_mask: np.ndarray | None = None, affine: bool = False) -> tuple[np.ndarray, int]:
    g_ref, s_ref = _gray_small(ref, max_side)
    g_scan, s_scan = _gray_small(scan, max_side)
    m_small = None if ref_mask is None else cv2.resize(ref_mask, (g_ref.shape[1], g_ref.shape[0]),
                                                       interpolation=cv2.INTER_NEAREST)

    sift = cv2.SIFT_create(nfeatures=8000)
    k1, d1 = sift.detectAndCompute(g_scan, None)
    k2, d2 = sift.detectAndCompute(g_ref, m_small)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        raise AlignmentError("not enough features to align (blank or unrelated images?)")

    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})
    good = [m for m, n in (p for p in matcher.knnMatch(d1, d2, k=2) if len(p) == 2)
            if m.distance < 0.75 * n.distance]
    if len(good) < 10:
        raise AlignmentError(f"only {len(good)} good feature matches")

    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    if affine:
        # Scanner: no perspective, but feed direction and sensor direction may scale differently.
        A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                                      maxIters=10000, confidence=0.999)
        H = None if A is None else np.vstack([A, [0, 0, 1]])
    else:
        H, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0, maxIters=10000, confidence=0.999)
    if H is None:
        raise AlignmentError("homography estimation failed")
    n_inl = int(inl.sum())
    if n_inl < 15:
        raise AlignmentError(f"only {n_inl} RANSAC inliers; images may not match")
    log.info("coarse: %d matches, %d inliers", len(good), n_inl)
    return _scale_h(H, s_scan, s_ref), n_inl


def refine_ecc(ref: np.ndarray, scan: np.ndarray, H0: np.ndarray, max_side: int = 3000,
               iterations: int = 100, eps: float = 1e-6,
               ref_mask: np.ndarray | None = None, rigid: bool = False) -> tuple[np.ndarray, float | None]:
    """Refine H0 with ECC (rigid: shift and rotation only). Returns (H, score); falls back to H0 if ECC fails."""
    g_ref, s = _gray_small(ref, max_side)
    h, w = g_ref.shape
    # Warp the scan at ECC resolution using H0 expressed at this scale.
    S = np.diag([s, s, 1.0])
    H0_s = S @ H0 @ np.linalg.inv(S)
    g_scan_full = cv2.cvtColor(scan, cv2.COLOR_RGB2GRAY)
    g_scan = cv2.resize(g_scan_full, (round(scan.shape[1] * s), round(scan.shape[0] * s)),
                        interpolation=cv2.INTER_AREA)
    del g_scan_full
    pre = cv2.warpPerspective(g_scan, H0_s, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full_like(g_scan, 255), H0_s, (w, h), flags=cv2.INTER_NEAREST)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    if ref_mask is not None:
        mask = cv2.bitwise_and(mask, cv2.resize(ref_mask, (w, h), interpolation=cv2.INTER_NEAREST))

    warp = np.eye(3, dtype=np.float32)[:2 if rigid else 3]
    try:
        score, warp = cv2.findTransformECC(
            g_ref.astype(np.float32), pre.astype(np.float32), warp,
            cv2.MOTION_EUCLIDEAN if rigid else cv2.MOTION_HOMOGRAPHY,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps),
            mask, 5,
        )
    except cv2.error as e:
        log.warning("ECC refinement failed, using coarse homography: %s", e)
        return H0, None
    # findTransformECC returns warp mapping ref -> pre; invert to pre -> ref.
    W = np.linalg.inv(np.vstack([warp, [0, 0, 1]]).astype(np.float64) if rigid else warp.astype(np.float64))
    H = np.linalg.inv(S) @ W @ H0_s @ S
    log.info("fine: ECC correlation %.4f", score)
    return H, float(score)


def refine_local(ref: np.ndarray, warped: np.ndarray, valid: np.ndarray,
                 ref_mask: np.ndarray | None = None, tile: int = 256, step: int = 128,
                 max_shift: float = 40.0, min_response: float = 0.15
                 ) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Correct smooth local misalignment left after the homography.

    Per-tile translation by phase correlation (a pure shift, so it cannot shear or
    distort content), outliers rejected against the neighbourhood median, then
    interpolated into a smooth field by normalized convolution and applied with remap.
    Tiles are large relative to text, so small defects cannot be "aligned away".
    Returns (warped, valid, max correction px, tiles used).
    """
    h, w = ref.shape[:2]
    g_ref = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)  # uint8; tiles converted to float on demand
    g_w = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    win = cv2.createHanningWindow((tile, tile), cv2.CV_32F)
    ys = list(range(0, max(1, h - tile + 1), step))
    xs = list(range(0, max(1, w - tile + 1), step))
    dx = np.zeros((len(ys), len(xs)), np.float32)
    dy = np.zeros_like(dx)
    ok = np.zeros(dx.shape, bool)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            sl = (slice(y, y + tile), slice(x, x + tile))
            if valid[sl].mean() < 250 or (ref_mask is not None and ref_mask[sl].mean() < 200):
                continue
            a, b = g_ref[sl].astype(np.float32), g_w[sl].astype(np.float32)
            if a.std() < 8 or b.std() < 8:  # blank paper: no information
                continue
            (sx, sy), resp = cv2.phaseCorrelate(a, b, win)
            if resp >= min_response and abs(sx) <= max_shift and abs(sy) <= max_shift:
                dx[i, j], dy[i, j], ok[i, j] = sx, sy, True
    del g_ref, g_w

    # Reject tiles that disagree with their neighbourhood.
    n_ok = int(ok.sum())
    if n_ok >= 4:
        for i, j in zip(*np.nonzero(ok)):
            nb = ok[max(0, i - 2):i + 3, max(0, j - 2):j + 3]
            if nb.sum() < 3:
                continue
            mx = np.median(dx[max(0, i - 2):i + 3, max(0, j - 2):j + 3][nb])
            my = np.median(dy[max(0, i - 2):i + 3, max(0, j - 2):j + 3][nb])
            if np.hypot(dx[i, j] - mx, dy[i, j] - my) > 4.0:
                ok[i, j] = False
    n_ok = int(ok.sum())
    if n_ok < 4:
        log.warning("local: only %d reliable tiles, skipping local alignment", n_ok)
        return warped, valid, 0.0, n_ok

    # Normalized convolution on the tile grid, then upsample to full res.
    wgt = ok.astype(np.float32)
    sig = 1.5
    sx_ = cv2.GaussianBlur(dx * wgt, (0, 0), sig)
    sy_ = cv2.GaussianBlur(dy * wgt, (0, 0), sig)
    ws = cv2.GaussianBlur(wgt, (0, 0), sig)
    far = ws < 1e-3
    ws = np.maximum(ws, 1e-3)
    fx, fy = sx_ / ws, sy_ / ws
    if far.any():  # cells far from any reliable tile: use the global median shift
        fx[far], fy[far] = np.median(dx[ok]), np.median(dy[ok])
    # Grid cell (i, j) is centred at (xs[j] + tile/2, ys[i] + tile/2): resize the grid over
    # the span of tile centres, then extend to the image edges by replication.
    off_x, off_y = xs[0] + tile // 2, ys[0] + tile // 2
    inner_w, inner_h = xs[-1] - xs[0] + 1, ys[-1] - ys[0] + 1
    pads = (off_y, max(0, h - off_y - inner_h), off_x, max(0, w - off_x - inner_w))
    fx_full = cv2.resize(fx, (inner_w, inner_h), interpolation=cv2.INTER_LINEAR)
    fy_full = cv2.resize(fy, (inner_w, inner_h), interpolation=cv2.INTER_LINEAR)
    fx_full = cv2.copyMakeBorder(fx_full, *pads, cv2.BORDER_REPLICATE)[:h, :w]
    fy_full = cv2.copyMakeBorder(fy_full, *pads, cv2.BORDER_REPLICATE)[:h, :w]

    max_px = float(np.sqrt(fx * fx + fy * fy).max())
    # Turn the displacement fields into absolute remap coordinates in place (no meshgrid copies).
    fx_full += np.arange(w, dtype=np.float32)[None, :]
    fy_full += np.arange(h, dtype=np.float32)[:, None]
    mx, my = np.ascontiguousarray(fx_full), np.ascontiguousarray(fy_full)
    out = cv2.remap(warped, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(255, 255, 255))
    valid = cv2.remap(valid, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    del mx, my, fx_full, fy_full
    log.info("local: %d/%d tiles reliable, correction up to %.1f px", n_ok, ok.size, max_px)
    return out, valid, max_px, n_ok


def _placement(H: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, float, float]:
    """Where H (scan -> design) finds the design's box on the scan: centre, scale, degrees clockwise."""
    x0, y0, x1, y1 = box
    pts = np.float64([[(x0 + x1) / 2, (y0 + y1) / 2], [x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    q = cv2.perspectiveTransform(pts[None], np.linalg.inv(H))[0]
    across = (q[2] + q[3] - q[1] - q[4]) / 2
    return q[0], float(np.hypot(*across)) / max(1, x1 - x0), float(np.degrees(np.arctan2(across[1], across[0])))


def _coarse_near(ref: np.ndarray, scan: np.ndarray, guess: np.ndarray, ref_mask: np.ndarray | None,
                 affine: bool) -> tuple[np.ndarray, int]:
    """Coarse alignment of an up whose place on the sheet is already known.

    Features may turn the up around (they see its direction better than the sheet search does), but
    not take it elsewhere: a neighbour in the crop, or a panel printed twice, can win the match. Then,
    and on a carton with too few features, start from the known place in whichever direction fits."""
    if ref_mask is not None:
        ys, xs = np.nonzero(ref_mask)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    else:
        box = (0, 0, ref.shape[1], ref.shape[0])
    c0, s0, _ = _placement(guess, box)
    try:
        H, n = coarse_homography(ref, scan, ref_mask=ref_mask, affine=affine)
        c, s, _ = _placement(H, box)
        if np.hypot(*(c - c0)) <= 0.15 * min(box[2] - box[0], box[3] - box[1]) and 0.8 < s / s0 < 1.25:
            return H, n
        log.warning("features place this up elsewhere (%.0f px off, scale %.2f): using its place on the sheet",
                    np.hypot(*(c - c0)), s / s0)
    except AlignmentError as e:
        log.warning("%s: using the up's place on the sheet", e)
    half_turn = np.float64([[-1, 0, box[0] + box[2]], [0, -1, box[1] + box[3]], [0, 0, 1]])
    fits = [refine_ecc(ref, scan, H0, ref_mask=ref_mask, rigid=True) for H0 in (guess, half_turn @ guess)]
    H, score = max(fits, key=lambda f: -1.0 if f[1] is None else f[1])
    if score is None or score < 0.5:
        raise AlignmentError("this up doesn't look like the design")
    return H, 0


def align(ref: np.ndarray, scan: np.ndarray, use_ecc: bool = True, use_local: bool = False,
          ref_mask: np.ndarray | None = None, rigid: bool = False, guess: np.ndarray | None = None) -> AlignResult:
    """rigid: affine only, no ECC or tile warp. For real prints whose elements can sit 1-2 mm
    from the design: a flexible fit bends towards those moved elements (up to 5% scale error
    seen on a real sheet). Each text block is then found individually by the text check.
    guess: scan -> design transform already known roughly (an up located on its sheet)."""
    turned = 0
    if guess is None:
        H, n_inl = coarse_homography(ref, scan, ref_mask=ref_mask, affine=rigid)
    else:
        H, n_inl = _coarse_near(ref, scan, guess, ref_mask, rigid)
        turned = round(_placement(H, (0, 0, ref.shape[1], ref.shape[0]))[2] / 90) % 4 * 90
    score = None
    if rigid:
        use_ecc = use_local = False
    if use_ecc:
        H, score = refine_ecc(ref, scan, H, ref_mask=ref_mask)
    h, w = ref.shape[:2]
    warped = cv2.warpPerspective(scan, H, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    valid = cv2.warpPerspective(np.full(scan.shape[:2], 255, np.uint8), H, (w, h),
                                flags=cv2.INTER_NEAREST)
    local_max = None
    if use_local:
        warped, valid, local_max, _ = refine_local(ref, warped, valid, ref_mask)
    return AlignResult(warped, valid, H, n_inl, score, local_max, turned)
