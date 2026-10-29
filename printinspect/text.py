"""Character-level text check against the reference PDF's own text layer.

The whole-image diff (diff.py) needs a few px of misregistration tolerance and blur,
which also hides small text errors (a missing decimal point, 0 -> 8, a broken stroke).
Here every word from the PDF is checked on its own:

  1. Word boxes and per-character boxes come from the PDF text layer (exact, no OCR),
     so this needs the design exported with live text, not outlines/image.
  2. The word is re-registered locally (template match + sub-pixel peak), which removes
     paper stretch / residual misalignment almost completely at word scale.
  3. Both crops are turned into ink coverage (0 = paper, 1 = ink) from the word's own
     paper and ink levels, on the colour channel where this text has most contrast.
  4. The expected print is predicted from the design: a blur (press + scanner optics) and a
     tone curve (dot gain), both fitted on the word itself. The residual (scan - prediction)
     gets only a small allowance at edges for sub-pixel offset, never a fixed dilation, so
     voids, cuts and spots touching a stroke are not hidden.
  5. Missing and extra ink are summed over a small radius (a whole missing period counts
     even when scanner blur leaves no single pixel strongly different); spots above the
     mass threshold are flagged and mapped back to the characters they touch.

A word that cannot be registered at all (missing, replaced, heavily damaged) is flagged
whole. Words the scan doesn't fully cover are reported as unchecked, never silently passed.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pymupdf

log = logging.getLogger(__name__)


@dataclass
class TextParams:
    # Pixel quantities are given at 300 DPI and scaled with the actual DPI.
    blur_sigma: float = 0.8     # px; radius over which ink differences are summed
    tolerance_px: float = 0.35  # allowed residual edge shift after word re-registration, px
    min_excess: float = 0.1     # per-pixel coverage noise floor (0..1) ignored before summing
    min_mass: float = 0.4       # flag when the summed ink difference reaches this (px² at 300 DPI)
    search_px: float = 4.0      # local re-registration search range
    min_corr: float = 0.6       # word correlation below this -> whole word flagged
    margin_pt: float = 1.5      # checked area around each word box, points


@dataclass
class Word:
    text: str
    line: str
    chars: list[tuple[str, tuple[float, float, float, float]]]  # (char, bbox in points)
    bbox: tuple[float, float, float, float]


@dataclass
class TextFlag:
    id: int
    kind: str          # "missing ink" | "extra ink" | "changed shape" | "word mismatch"
    word: str
    chars: str         # characters the blob touches ("" = between characters)
    line: str
    x: int
    y: int
    w: int
    h: int
    mass: float
    corr: float
    x_mm: float = 0.0
    y_mm: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def message(self) -> str:
        if self.kind == "word mismatch":
            return f'Word "{self.word}" does not match the design'
        if self.kind == "changed shape":
            return f'"{self.word}": character{"s" if len(self.chars) > 1 else ""} "{self.chars}" printed differently'
        where = f' at "{self.chars}"' if self.chars else ""
        return f'{self.kind.capitalize()} in "{self.word}"{where}'


@dataclass
class TextResult:
    words: int
    flags: list[TextFlag]
    unchecked: list[str] = field(default_factory=list)


def extract_words(pdf_path: Path, page_no: int = 0) -> list[Word]:
    """Words with per-character boxes (points, in the rendered page orientation)."""
    words: list[Word] = []
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_no]
        rot = page.rotation_matrix if page.rotation else None
        raw = page.get_text("rawdict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
        for block in raw["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block["lines"]:
                chars = []
                for span in line["spans"]:
                    if span.get("alpha", 255) == 0:  # invisible text (e.g. OCR layer)
                        continue
                    for ch in span["chars"]:
                        r = pymupdf.Rect(ch["bbox"])
                        if rot is not None:
                            r = r * rot
                        chars.append((ch["c"], (r.x0, r.y0, r.x1, r.y1)))
                line_text = "".join(c for c, _ in chars).strip()
                cur: list = []
                for c, b in chars + [(" ", (0, 0, 0, 0))]:
                    if c.isspace():
                        boxes = [bb for _, bb in cur if bb[2] > bb[0] and bb[3] > bb[1]]
                        if boxes:
                            bb = (min(b_[0] for b_ in boxes), min(b_[1] for b_ in boxes),
                                  max(b_[2] for b_ in boxes), max(b_[3] for b_ in boxes))
                            words.append(Word("".join(c_ for c_, _ in cur), line_text, cur, bb))
                        cur = []
                    else:
                        cur.append((c, b))
    return words


def _subpixel(res: np.ndarray, x: int, y: int) -> tuple[float, float]:
    def peak(a: float, b: float, c: float) -> float:
        d = a - 2 * b + c
        return 0.0 if abs(d) < 1e-9 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
    h, w = res.shape
    dx = peak(res[y, x - 1], res[y, x], res[y, x + 1]) if 0 < x < w - 1 else 0.0
    dy = peak(res[y - 1, x], res[y, x], res[y + 1, x]) if 0 < y < h - 1 else 0.0
    return x + dx, y + dy


def _refine_affine(R: np.ndarray, S_big: np.ndarray, M0: np.ndarray) -> np.ndarray:
    """ECC affine refinement of the word's translation M0 (maps window px -> S_big px).

    Long words (brand names, 20-40 pt) see paper stretch and slight rotation within the
    word; a pure shift leaves sub-pixel residue along every long edge. The affine is
    bounded (scale/shear within 1%), so it can't reshape a glyph to hide a defect."""
    try:
        _, M = cv2.findTransformECC(R, S_big, M0.copy(), cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5), None, 3)
    except cv2.error:
        return M0
    if np.abs(M[:, :2] - np.eye(2)).max() > 0.01 or np.abs(M[:, 2] - M0[:, 2]).max() > 1.5:
        return M0
    return M


def _coverage(img: np.ndarray, paper: float, ink: float) -> np.ndarray:
    d = paper - ink
    if abs(d) < 1e-3:
        d = 1e-3
    return np.clip((paper - img) / d, -0.5, 1.5).astype(np.float32)


class RefRenderer:
    """Renders reference windows straight from the PDF, supersampled and averaged down.

    A direct render snaps glyph stems to the pixel grid (up to a full grey step at an
    edge), which a printed scan never does; area-averaging a 4x render gives the true
    ink coverage per pixel. Uses one cached display list, so per-word renders are cheap."""

    def __init__(self, pdf_path: Path, page_no: int, dpi: int, factor: int = 4) -> None:
        self.doc = pymupdf.open(pdf_path)
        page = self.doc[page_no]
        self.ok = page.rotation == 0  # rotated pages: fall back to the plain raster
        self.dl = page.get_displaylist()
        self.dpi, self.f = dpi, factor

    def window(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        z = 72.0 / self.dpi
        clip = pymupdf.Rect(x0 * z, y0 * z, x1 * z, y1 * z)
        zoom = self.f * self.dpi / 72
        pix = self.dl.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip,
                                 colorspace=pymupdf.csRGB, alpha=False)
        a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        return cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        self.doc.close()


def check_text(ref_rgb: np.ndarray, scan_rgb: np.ndarray, valid: np.ndarray, words: list[Word],
               dpi: int, params: TextParams | None = None, renderer: RefRenderer | None = None) -> TextResult:
    p = params or TextParams()
    s = dpi / 72.0
    k = dpi / 300.0
    search = max(2, round(p.search_px * k))
    min_mass = p.min_mass * k * k
    margin = round(p.margin_pt * s)
    H, W = ref_rgb.shape[:2]
    flags: list[TextFlag] = []
    owner: list[int] = []  # index of the word whose check raised each flag
    unchecked: list[str] = []

    for wi, wd in enumerate(words):
        x0 = int(np.floor(wd.bbox[0] * s)) - margin
        y0 = int(np.floor(wd.bbox[1] * s)) - margin
        x1 = int(np.ceil(wd.bbox[2] * s)) + margin
        y1 = int(np.ceil(wd.bbox[3] * s)) + margin
        if x0 - search < 0 or y0 - search < 0 or x1 + search > W or y1 + search > H or \
                valid[y0:y1, x0:x1].min() == 0:
            unchecked.append(wd.text)
            continue
        ref = (renderer.window(x0, y0, x1, y1) if renderer is not None and renderer.ok
               else ref_rgb[y0:y1, x0:x1]).astype(np.float32)
        # Channel where this text stands out most from its background.
        lo = np.percentile(ref.reshape(-1, 3), 3, axis=0)
        hi = np.percentile(ref.reshape(-1, 3), 97, axis=0)
        c = int(np.argmax(hi - lo))
        R = ref[..., c]
        S_big = scan_rgb[y0 - search:y1 + search, x0 - search:x1 + search, c].astype(np.float32)

        if R.std() < 1.0:  # nothing printed in the design here (e.g. a space-only "word")
            continue
        res = cv2.matchTemplate(S_big, R, cv2.TM_CCOEFF_NORMED)
        _, corr, _, loc = cv2.minMaxLoc(res)
        ox, oy = _subpixel(res, *loc)
        M = _refine_affine(R, S_big, np.float32([[1, 0, ox], [0, 1, oy]]))
        S = cv2.warpAffine(S_big, M, (R.shape[1], R.shape[0]),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        if corr < p.min_corr:
            flags.append(TextFlag(0, "word mismatch", wd.text, wd.text, wd.line, x0, y0, x1 - x0, y1 - y0,
                                  0.0, round(float(corr), 3)))
            owner.append(wi)
            continue

        # Ink coverage, each image from its own paper / ink levels (robust to tone and paper tint).
        paper_r, ink_r = float(np.percentile(R, 97)), float(np.percentile(R, 3))
        cr = _coverage(R, paper_r, ink_r)
        core = cv2.erode((cr > 0.6).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        bg = cv2.erode((cr < 0.1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        paper_s = float(np.median(S[bg])) if bg.any() else float(np.percentile(S, 97))
        ink_s = float(np.median(S[core])) if core.sum() >= 4 else float(np.percentile(S, 3))
        cs = _coverage(S, paper_s, ink_s)

        # Predict the print from the design: blur (press + scanner optics) and a tone curve
        # (dot gain, ink density), both fitted on this word. Defects are a small part of
        # the word, so they barely move the fit, and then stand out in the residual. A second
        # fit without the clearly-wrong pixels keeps a big defect (a whole missing character)
        # from skewing the model and raising echoes elsewhere in the same word.
        crc = np.clip(cr, 0, 1)
        pred = _predict_print(crc, cs, k)
        outl = cv2.dilate((np.abs(cs - pred) > 0.3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if outl.any() and not outl.all():
            pred = _predict_print(crc, cs, k, ~outl)
        res_ = cs - pred
        # Edges: allow the residual of a small sub-pixel edge shift (gradient x tolerance)
        # rather than a fixed dilation, so a void or spot touching a stroke is still seen.
        gx = cv2.Sobel(pred, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(pred, cv2.CV_32F, 0, 1, ksize=3) / 8
        allow = np.sqrt(gx * gx + gy * gy) * p.tolerance_px + p.min_excess
        # The window's outer rim cuts through neighbouring glyphs, which their own words check.
        rim = max(2, round(2 * k))
        sig = p.blur_sigma * k
        area = 2 * np.pi * sig * sig  # local sum = Gaussian mean x this
        found: list[TextFlag] = []
        for kind, v in (("missing ink", -res_ - allow), ("extra ink", res_ - allow)):
            v = np.maximum(v, 0)
            v[:rim], v[-rim:], v[:, :rim], v[:, -rim:] = 0, 0, 0, 0
            # Ink mass within ~1.5 sigma: catches a whole missing period even when no single
            # pixel of it differs strongly after scanner blur.
            local = cv2.GaussianBlur(v, (0, 0), sig) * area
            mask = (local >= min_mass).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for i in range(1, n):
                mass = float(local[lab == i].max())
                bx, by, bw, bh = (int(q) for q in st[i, :4])
                found.append(_char_flag(kind, wd, s, x0, y0, bx, by, bw, bh, mass / (k * k), corr))
        merged = _merge(found, wd, s, gap=10 ** 6)  # one flag per word, naming every affected character
        flags.extend(merged)
        owner.extend([wi] * len(merged))

    flags = _dedupe(flags, owner, words, s)
    px_mm = 25.4 / dpi
    flags.sort(key=lambda f: (f.y // max(1, round(3 * s)), f.x))
    for i, f in enumerate(flags, 1):
        f.id, f.x_mm, f.y_mm = i, round(f.x * px_mm, 2), round(f.y * px_mm, 2)
    log.info("text: %d words, %d flagged, %d unchecked", len(words), len(flags), len(unchecked))
    return TextResult(len(words), flags, unchecked)


def _char_flag(kind: str, wd: Word, s: float, x0: int, y0: int, bx: int, by: int, bw: int, bh: int,
               mass: float, corr: float) -> TextFlag:
    """Flag for a blob at (bx, by, bw, bh) in the word window; names the characters it touches."""
    hit = "".join(ch for ch, cb in wd.chars
                  if cb[0] * s - x0 < bx + bw and bx < cb[2] * s - x0 and
                  cb[1] * s - y0 < by + bh and by < cb[3] * s - y0)
    return TextFlag(0, kind, wd.text, hit, wd.line, x0 + bx, y0 + by, bw, bh,
                    round(mass, 1), round(float(corr), 3))


def _merge(found: list[TextFlag], wd: Word, s: float, gap: int) -> list[TextFlag]:
    """One flag per defect: merge a word's blobs that lie within `gap` px of each other
    (a changed letter shows as several missing + extra blobs)."""
    groups: list[list[TextFlag]] = []
    for f in found:
        hit = [g for g in groups if any(f.x - gap <= o.x + o.w and o.x - gap <= f.x + f.w and
                                        f.y - gap <= o.y + o.h and o.y - gap <= f.y + f.h for o in g)]
        for g in hit:
            groups.remove(g)
        groups.append(sum(hit, []) + [f])
    out = []
    for g in groups:
        x0, y0 = min(f.x for f in g), min(f.y for f in g)
        x1, y1 = max(f.x + f.w for f in g), max(f.y + f.h for f in g)
        kinds = {f.kind for f in g}
        kind = kinds.pop() if len(kinds) == 1 else "changed shape"
        mf = _char_flag(kind, wd, s, 0, 0, x0, y0, x1 - x0, y1 - y0, sum(f.mass for f in g), g[0].corr)
        out.append(mf)
    return out


def _predict_print(cr: np.ndarray, cs: np.ndarray, k: float, use: np.ndarray | None = None,
                   bins: int = 24) -> np.ndarray:
    """Blur cr with the best-fitting Gaussian, then map through a per-word tone curve
    (median scan coverage per blurred-design level), fitted on the `use` pixels only.
    Returns the predicted scan coverage for every pixel."""
    best, best_err = None, np.inf
    edges = np.linspace(0, 1, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    use = np.ones(cr.shape, bool) if use is None else use
    for sig in (0.0, 0.3, 0.5, 0.75, 1.0, 1.4):  # 0 = sharp digital render (PDF vs PDF)
        rb = cv2.GaussianBlur(cr, (0, 0), sig * k) if sig > 0 else cr
        idx = np.clip((rb * bins).astype(np.int32), 0, bins - 1)
        iu, cu = idx[use], cs[use]
        curve = np.full(bins, np.nan, np.float32)
        for b in np.unique(iu):
            curve[b] = np.median(cu[iu == b])
        ok = ~np.isnan(curve)
        curve = np.interp(centers, centers[ok], curve[ok]).astype(np.float32)
        pred = np.interp(rb, centers, curve).astype(np.float32)
        err = float(np.mean(np.abs(cu - pred[use])))
        if err < best_err:
            best, best_err = pred, err
    return best


def _dedupe(flags: list[TextFlag], owner: list[int], words: list[Word], s: float) -> list[TextFlag]:
    """Neighbouring words' check windows overlap, so one defect can be found several times.
    A flag inside another word's box is left to that word's own check; flags between
    words (e.g. a stray spot in a gap) are kept and de-duplicated by position."""
    def inside(f: TextFlag, w: Word) -> bool:
        cx, cy = f.x + f.w / 2, f.y + f.h / 2
        return w.bbox[0] * s <= cx <= w.bbox[2] * s and w.bbox[1] * s <= cy <= w.bbox[3] * s
    kept = []
    for f, wi in zip(flags, owner):
        if f.kind != "word mismatch" and not inside(f, words[wi]) and                 any(inside(f, w) for j, w in enumerate(words) if j != wi):
            continue
        kept.append(f)
    out: list[TextFlag] = []
    for f in sorted(kept, key=lambda f: -(f.w * f.h)):
        if not any(g.x <= f.x + f.w // 2 <= g.x + g.w and g.y <= f.y + f.h // 2 <= g.y + g.h for g in out):
            out.append(f)
    return out
