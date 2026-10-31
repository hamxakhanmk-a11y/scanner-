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


def photo_mask(pdf_path: Path, shape: tuple[int, int], dpi: int, page: int = 0, pad_px: int = 3,
               max_share: float = 0.2) -> np.ndarray | None:
    """uint8 0/255 mask of pictures placed in the design PDF (photos, logos, gradients); None if none.

    A printed picture is screened and tone-shifted, so it never matches its file pixel for pixel.
    A picture covering much of the page may be a flattened design holding the text, so it is left out."""
    s = dpi / 72.0
    mask = np.zeros(shape, np.uint8)
    with pymupdf.open(pdf_path) as doc:
        pg = doc[page]
        rot = pg.rotation_matrix if pg.rotation else None
        page_area = abs(pg.rect)
        for info in pg.get_image_info():
            r = pymupdf.Rect(info["bbox"])
            if abs(r) > max_share * page_area:
                continue
            if rot is not None:
                r = r * rot
            mask[max(0, round(r.y0 * s) - pad_px):max(0, round(r.y1 * s) + pad_px),
                 max(0, round(r.x0 * s) - pad_px):max(0, round(r.x1 * s) + pad_px)] = 255
    return mask if mask.any() else None


def dieline_mask(pdf_path: Path, shape: tuple[int, int], dpi: int, page: int = 0, pad_px: int = 4) -> np.ndarray | None:
    """uint8 0/255 mask of the cutting lines on the design page (they are never printed).

    CorelDRAW exports put the dieline as thin dark strokes (~0.5 pt) around the panels. Returns
    None if the page has none. pad_px allows for the alignment error along the line."""
    s = dpi / 72.0
    mask = np.zeros(shape, np.uint8)
    found = False
    with pymupdf.open(pdf_path) as doc:
        for g in doc[page].get_drawings():
            col, width = g.get("color"), g.get("width") or 0
            if not col or max(col) > 0.3 or not 0.4 <= width <= 0.6:
                continue
            thick = max(1, round(width * s) + 2 * pad_px)
            for item in g["items"]:
                pts = []
                if item[0] == "l":
                    pts = [item[1], item[2]]
                elif item[0] == "re":
                    r = item[1]
                    pts = [r.tl, r.tr, r.br, r.bl, r.tl]
                elif item[0] == "qu":
                    q = item[1]
                    pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
                elif item[0] == "c":
                    p0, p1, p2, p3 = item[1:5]
                    pts = [p0 * (1 - t) ** 3 + p1 * 3 * t * (1 - t) ** 2 + p2 * 3 * t * t * (1 - t) + p3 * t ** 3
                           for t in np.linspace(0, 1, 16).tolist()]
                if pts:
                    arr = np.array([[round(p.x * s), round(p.y * s)] for p in pts], np.int32)
                    cv2.polylines(mask, [arr], False, 255, thick)
                    found = True
    return mask if found else None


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
