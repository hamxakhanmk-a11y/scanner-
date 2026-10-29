"""Helpers for handheld photos (no scanner): substrate masking and lighting flattening.

These compensate for things a production scanner won't have: a background around the
die-cut, and uneven illumination across the sheet.
"""

from __future__ import annotations

import cv2
import numpy as np


def _small(gray: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = gray.shape
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        gray = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return gray, s


def substrate_mask(rgb: np.ndarray, erode_px: int = 15, max_side: int = 1500) -> np.ndarray:
    """uint8 0/255 mask of the printed board (largest bright object, holes filled)."""
    h, w = rgb.shape[:2]
    gray, s = _small(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), max_side)
    gray = cv2.GaussianBlur(gray, (0, 0), 2)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n <= 1:
        return np.full((h, w), 255, np.uint8)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    obj = np.where(labels == biggest, 255, 0).astype(np.uint8)

    # Fill holes (dark print inside the board): everything not reachable from outside.
    contours, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(obj)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)

    mask = cv2.resize(filled, (w, h), interpolation=cv2.INTER_NEAREST)
    if erode_px > 0:
        mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1,) * 2))
    return mask


def flatten_illumination(rgb: np.ndarray, mask: np.ndarray, max_side: int = 1500,
                         target: float = 240.0) -> np.ndarray:
    """Divide out slow lighting variation, estimated as the local paper-white level."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray[mask == 0] = 0
    small, s = _small(gray, max_side)
    del gray
    k = max(15, int(max(small.shape) / 12) | 1)
    white = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    white = cv2.GaussianBlur(white.astype(np.float32), (0, 0), k / 2)
    white = cv2.resize(white, (w, h), interpolation=cv2.INTER_LINEAR)
    np.maximum(white, 40.0, out=white)
    gain = (target / white)[..., None]
    del white
    out = rgb.astype(np.float32)
    out *= gain
    return np.clip(out, 0, 255).astype(np.uint8)
