"""Loading the reference (PDF rasterization) and the scan."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Allow large sheets (36x25in @ 300 DPI ~ 81 MP). Must be set before cv2 import.
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2**31 - 1))

import cv2  # noqa: E402
import pymupdf  # noqa: E402


def imread(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """cv2.imread that also works for non-ASCII paths on Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags)


def imwrite(path: Path, img: np.ndarray, params: list[int] | None = None) -> bool:
    """cv2.imwrite that also works for non-ASCII paths on Windows."""
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img, params or [])
    if ok:
        buf.tofile(str(path))
    return bool(ok)


def rasterize_pdf(pdf_path: Path, dpi: int = 300, page: int = 0, supersample: int = 1) -> np.ndarray:
    """Rasterize one PDF page to an RGB uint8 array (H, W, 3).

    supersample > 1 renders at that multiple and area-averages down: true ink coverage per
    pixel instead of glyph stems snapped to the pixel grid (matters for PDF vs PDF).
    Note: no ICC conversion yet (pipeline step 1 calls for a press profile;
    milestone 1 compares in device RGB after photometric normalization).
    """
    with pymupdf.open(pdf_path) as doc:
        if not 0 <= page < doc.page_count:
            raise ValueError(f"page {page} out of range (PDF has {doc.page_count})")
        pg = doc[page]
        w, h = round(pg.rect.width * dpi / 72), round(pg.rect.height * dpi / 72)
        while supersample > 1 and w * h * supersample ** 2 > 150_000_000:  # keep the render < 150 MP
            supersample -= 1
        pix = pg.get_pixmap(dpi=dpi * supersample, colorspace=pymupdf.csRGB, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if supersample > 1:
            return cv2.resize(arr, (round(pix.width / supersample), round(pix.height / supersample)),
                              interpolation=cv2.INTER_AREA)
        return arr.copy()  # detach from pixmap buffer


def load_scan(path: Path) -> np.ndarray:
    """Load a scan (TIFF/PNG/JPEG) as RGB uint8 (H, W, 3).

    Milestone 1 handles a single up, so a plain decode is fine. Full sheets
    will move to pyvips / tiled reads (pipeline step 2).
    """
    if path.suffix.lower() in (".heic", ".heif"):  # phone photos
        return _load_heif(path)
    img = imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not read image: {path}")
    if img.dtype != np.uint8:  # e.g. 16-bit TIFF
        img = (img / 257).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _load_heif(path: Path) -> np.ndarray:
    from PIL import Image, ImageOps
    from pillow_heif import register_heif_opener

    register_heif_opener()
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB")).copy()


def load_any(path: Path, dpi: int = 300, page: int = 0, supersample: int = 1) -> np.ndarray:
    """PDF (rasterized at dpi) or image file, as RGB uint8."""
    if path.suffix.lower() == ".pdf":
        return rasterize_pdf(path, dpi, page, supersample)
    return load_scan(path)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"failed to write {path}")
