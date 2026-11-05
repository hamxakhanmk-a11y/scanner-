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
    moved_mm: float = 0.5       # report a block this far from the up's overall position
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
    block: int = -1    # index of the word/block whose check raised it
    dx: int = 0        # how far from the design position that block was printed (for the crop)
    dy: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def message(self) -> str:
        if self.kind == "extra print":
            return "Printing where the design has nothing"
        if not self.word:
            return {"word mismatch": "Text or graphic in the design not found in the print",
                    "missing ink": "Ink missing compared with the design", "extra ink": "Extra ink compared with the design",
                    "changed shape": "Shape printed differently from the design"}[self.kind]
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
    moved: list[dict] = field(default_factory=list)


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


def blocks_from_design(ref_rgb: np.ndarray, mask: np.ndarray, ignore: np.ndarray | None, dpi: int,
                       words: list[Word]) -> list[Word]:
    """Text-line / graphic blocks found in the design image, for text exported as outlines.

    Anything that contrasts with its local background is ink; ink is grouped into line-sized
    blocks. They have no characters to name, but get exactly the same shape comparison, in any
    language. Areas already covered by live-text words are left to those words."""
    k = dpi / 300.0
    s = dpi / 72.0
    gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    bg = cv2.medianBlur(gray, max(3, round(51 * k)) | 1)
    ink = (cv2.absdiff(gray, bg) > 35).astype(np.uint8)
    # Not the carton's outer edge or the dieline: those are boundaries, not printed content.
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, round(25 * k)) | 1,) * 2))
    ink[inner == 0] = 0
    if ignore is not None:
        ink[cv2.dilate(ignore, np.ones((max(3, round(9 * k)) | 1,) * 2, np.uint8)) > 0] = 0
    for w in words:
        ink[int(w.bbox[1] * s):int(np.ceil(w.bbox[3] * s)), int(w.bbox[0] * s):int(np.ceil(w.bbox[2] * s))] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= max(3, round(4 * k * k))
    # Long thin shapes are the boundaries between colour panels, not text.
    long_thin = (st[:, cv2.CC_STAT_AREA] < 0.12 * st[:, cv2.CC_STAT_WIDTH] * st[:, cv2.CC_STAT_HEIGHT]) & \
        (np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) > 400 * k)
    keep &= ~long_thin
    keep[0] = False
    ink = keep[lab].astype(np.uint8)
    grouped = cv2.dilate(ink, np.ones((max(1, round(5 * k)), max(1, round(15 * k))), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in st[i, :4])
        if w * h >= round(30 * k * k):
            b = (x / s, y / s, (x + w) / s, (y + h) / s)
            out.append(Word("", "", [], b))
    return out


def _best_channel(ref: np.ndarray, soft: np.ndarray | None, k: float) -> int:
    """The colour channel in which to compare a block: the widest range outside its pictures, unless
    most of the content hardly shows in that channel. Next to something white the red channel has
    the widest range, yet black text on green hardly shows in it, so that text would go unchecked."""
    soft = soft if soft is not None and soft.mean() < 0.5 else None  # a block that is mainly a picture
    plain = ref[~soft] if soft is not None else ref.reshape(-1, 3)
    widest = int(np.argmax(np.percentile(plain, 97, axis=0) - np.percentile(plain, 3, axis=0)))
    size = max(3, round(51 * k)) | 1
    d = np.stack([cv2.absdiff(ref[..., c], cv2.medianBlur(ref[..., c], size)) for c in range(3)], axis=-1)
    ink = d.max(axis=-1) > 35
    if soft is not None and (ink & ~soft).any():
        ink &= ~soft
    if not ink.any():
        return widest
    shown = np.median(d[ink], axis=0)
    return widest if shown[widest] >= 0.5 * shown.max() else int(np.argmax(shown))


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


def check_text(ref_rgb: np.ndarray, scan_rgb: np.ndarray | None, valid: np.ndarray | None, words: list[Word],
               dpi: int, params: TextParams | None = None, renderer: RefRenderer | None = None,
               ignore: np.ndarray | None = None, combined: dict[int, np.ndarray] | None = None,
               photos: np.ndarray | None = None) -> TextResult:
    """`combined` replaces the scan: for each word index, its own lined-up print, padded by the search range.
    Inside `photos` only differences of about 10 px and up count: a printed picture never matches its file exactly."""
    p = params or TextParams()
    s = dpi / 72.0
    k = dpi / 300.0
    search = max(2, round(p.search_px * k))
    min_mass = p.min_mass * k * k
    margin = round(p.margin_pt * s)
    H, W = ref_rgb.shape[:2]
    flags: list[TextFlag] = []
    owner: list[int] = []  # index of the word whose check raised each flag
    placed: list[tuple[int, float, float]] = []  # (word, dx, dy): where each word was found
    unchecked: list[str] = []

    for wi, wd in enumerate(words):
        x0 = int(np.floor(wd.bbox[0] * s)) - margin
        y0 = int(np.floor(wd.bbox[1] * s)) - margin
        x1 = int(np.ceil(wd.bbox[2] * s)) + margin
        y1 = int(np.ceil(wd.bbox[3] * s)) + margin
        if x0 - search < 0 or y0 - search < 0 or x1 + search > W or y1 + search > H or \
                (wi not in combined if combined is not None else valid[y0:y1, x0:x1].min() == 0):
            unchecked.append(wd.text or f"block at {x0 * 25.4 / dpi:.0f}, {y0 * 25.4 / dpi:.0f} mm")
            continue
        ref = (renderer.window(x0, y0, x1, y1) if renderer is not None and renderer.ok
               else ref_rgb[y0:y1, x0:x1]).astype(np.float32)
        soft_win = None if photos is None else photos[y0:y1, x0:x1] > 0
        c = _best_channel(ref_rgb[y0:y1, x0:x1], soft_win, k)
        R = ref[..., c]
        S_big = (combined[wi][..., c] if combined is not None else
                 scan_rgb[y0 - search:y1 + search, x0 - search:x1 + search, c]).astype(np.float32)

        if R.std() < 1.0:  # nothing printed in the design here (e.g. a space-only "word")
            continue
        res = cv2.matchTemplate(S_big, R, cv2.TM_CCOEFF_NORMED)
        _, corr, _, loc = cv2.minMaxLoc(res)
        ox, oy = _subpixel(res, *loc)
        M = _refine_affine(R, S_big, np.float32([[1, 0, ox], [0, 1, oy]]))
        if corr >= p.min_corr:
            placed.append((wi, float(M[0, 2]) - search, float(M[1, 2]) - search))
        S = cv2.warpAffine(S_big, M, (R.shape[1], R.shape[0]),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        if corr < p.min_corr:
            flags.append(TextFlag(0, "word mismatch", wd.text, wd.text, wd.line, x0, y0, x1 - x0, y1 - y0,
                                  0.0, round(float(corr), 3)))
            owner.append(wi)
            continue

        # Ink coverage, each image from its own paper / ink levels (robust to tone and paper tint).
        plain = R if soft_win is None or soft_win.mean() >= 0.5 else R[~soft_win]  # pictures don't set the levels
        paper_r, ink_r = float(np.percentile(plain, 97)), float(np.percentile(plain, 3))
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
            if soft_win is not None and soft_win.any():
                coarse = cv2.GaussianBlur(res_ if kind == "extra ink" else -res_, (0, 0), 3 * k) - 0.35
                v[soft_win] = np.maximum(coarse[soft_win], 0)
            v[:rim], v[-rim:], v[:, :rim], v[:, -rim:] = 0, 0, 0, 0
            if ignore is not None:
                v[ignore[y0:y1, x0:x1] > 0] = 0
            # Ink mass within ~1.5 sigma: catches a whole missing period even when no single
            # pixel of it differs strongly after scanner blur.
            local = cv2.GaussianBlur(v, (0, 0), sig) * area
            mask = (local >= min_mass).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for i in range(1, n):
                mass = float(local[lab == i].max())
                bx, by, bw, bh = (int(q) for q in st[i, :4])
                if _explained_by_shift(pred, cs, allow, 1 if kind == "extra ink" else -1, (bx, by, bw, bh),
                                       min_mass, sig, area, k):
                    continue
                found.append(_char_flag(kind, wd, s, x0, y0, bx, by, bw, bh, mass / (k * k), corr))
        merged = _merge(found, wd, s, gap=10 ** 6)  # one flag per word, naming every affected character
        for f in merged:
            f.block = wi
        flags.extend(merged)
        owner.extend([wi] * len(merged))

    flags = _dedupe(flags, owner, words, s)
    px_mm = 25.4 / dpi
    flags.sort(key=lambda f: (f.y // max(1, round(3 * s)), f.x))
    for i, f in enumerate(flags, 1):
        f.id, f.x_mm, f.y_mm = i, round(f.x * px_mm, 2), round(f.y * px_mm, 2)
    moved = _moved(placed, words, s, dpi, p.moved_mm)
    log.info("text: %d words, %d flagged, %d unchecked, %d moved", len(words), len(flags), len(unchecked), len(moved))
    return TextResult(len(words), flags, unchecked, moved)


def _moved(placed: list[tuple[int, float, float]], words: list[Word], s: float, dpi: int,
           limit_mm: float) -> list[dict]:
    """Blocks printed away from where the design has them, relative to the up as a whole."""
    if len(placed) < 3:
        return []
    mx = float(np.median([q[1] for q in placed]))
    my = float(np.median([q[2] for q in placed]))
    out = []
    for wi, dx, dy in placed:
        d = float(np.hypot(dx - mx, dy - my)) * 25.4 / dpi
        if d > limit_mm:
            b = words[wi].bbox
            out.append({"word": words[wi].text, "x": round(b[0] * s), "y": round(b[1] * s),
                        "w": round((b[2] - b[0]) * s), "h": round((b[3] - b[1]) * s),
                        "x_mm": round(b[0] * s * 25.4 / dpi, 1), "y_mm": round(b[1] * s * 25.4 / dpi, 1),
                        "moved_mm": round(d, 1)})
    return out


def _explained_by_shift(want: np.ndarray, got: np.ndarray, allow: np.ndarray, sign: int, box: tuple[int, int, int, int],
                        mass: float, sig: float, area: float, k: float) -> bool:
    """Does a difference vanish when just its surroundings are lined up again?

    Paper stretch and press movement shift small areas by a pixel or so within a block, which
    leaves slivers along edges. The shift is fitted on the whole patch, so ink that is really
    missing or extra stays different: no shift can make it appear or disappear."""
    x, y, w, h = box
    pad, reach = round(14 * k), max(2, round(6 * k))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(want.shape[1], x + w + pad), min(want.shape[0], y + h + pad)
    A = want[y0:y1, x0:x1]
    if A.std() < 0.02 or min(A.shape) < 7:  # nothing around it to line up on
        return False
    t0, l0 = reach - min(reach, y0), reach - min(reach, x0)
    b0, r0 = reach - min(reach, want.shape[0] - y1), reach - min(reach, want.shape[1] - x1)
    big = cv2.copyMakeBorder(got[max(0, y0 - reach):y1 + reach, max(0, x0 - reach):x1 + reach],
                             t0, b0, l0, r0, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(big, A, cv2.TM_CCOEFF_NORMED)
    _, _, _, loc = cv2.minMaxLoc(res)
    ox, oy = _subpixel(res, *loc)
    moved = cv2.warpAffine(big, np.float32([[1, 0, ox], [0, 1, oy]]), (A.shape[1], A.shape[0]),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    v = np.maximum(sign * (moved - A) - allow[y0:y1, x0:x1], 0)
    return float((cv2.GaussianBlur(v, (0, 0), sig) * area).max()) < mass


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
        mf = _char_flag(kind, wd, s, 0, 0, x0, y0, x1 - x0, y1 - y0, max(f.mass for f in g), g[0].corr)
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


@dataclass
class SheetCheck:
    combined: dict[int, np.ndarray]    # word index -> the sheet's combined print of it, padded by the search range
    moved: list[dict]                  # blocks printed away from their design position
    up_flags: dict[int, list[TextFlag]]  # index into the ups list -> where that up differs from the others
    found_at: dict[int, list[tuple[int, int, int, int, int, int]]] = field(default_factory=dict)  # up -> design box, offset
    block_at: dict[int, dict[int, tuple[int, int, int, int, int, int]]] = field(default_factory=dict)  # up -> block -> same


def _peaks(res: np.ndarray, near: float, sup: int, most: int = 3) -> list[tuple[float, tuple[int, int]]]:
    """The best match and any others nearly as good (at least `sup` px away from each other)."""
    res = res.copy()
    out: list[tuple[float, tuple[int, int]]] = []
    while len(out) < most:
        _, corr, _, loc = cv2.minMaxLoc(res)
        if out and corr < out[0][0] - near:
            break
        out.append((float(corr), loc))
        res[max(0, loc[1] - sup):loc[1] + sup + 1, max(0, loc[0] - sup):loc[0] + sup + 1] = -1.0
    return out


def _follow_neighbours(ref_rgb: np.ndarray, warped: list[np.ndarray], words: list[Word], s: float, search: int,
                       wide: int, margin: int, photos: np.ndarray | None) -> dict[int, dict[int, tuple[int, int]]]:
    """Where each block was printed, when that may be further from the design than the normal search.

    A design file can be laid out differently from the plates (an approval drawing: panels in
    another order, a blank line added), so whole sections sit millimetres away. Big blocks are
    distinctive enough to be searched for widely. A small one could match the wrong mark, and a
    line can match a similar line nearby ("joint disorders such" / "joint disorders."), so those
    go where the unambiguous big blocks around them went. Returns word index -> up index -> offset."""
    H, W = ref_rgb.shape[:2]
    k = s / (300 / 72)
    sup = max(3, round(6 * k))
    found: list[tuple[float, float, np.ndarray]] = []  # centre, offset per up (nan = not found well)
    follow = []  # (word, centre, candidate offsets per up or None for a small block)
    out: dict[int, dict[int, tuple[int, int]]] = {}
    for wi, wd in enumerate(words):
        x0, y0 = int(np.floor(wd.bbox[0] * s)) - margin, int(np.floor(wd.bbox[1] * s)) - margin
        x1, y1 = int(np.ceil(wd.bbox[2] * s)) + margin, int(np.ceil(wd.bbox[3] * s)) + margin
        reach = wide if x0 - wide >= 0 and y0 - wide >= 0 and x1 + wide <= W and y1 + wide <= H else search
        if x0 - reach < 0 or y0 - reach < 0 or x1 + reach > W or y1 + reach > H:
            continue
        ref = ref_rgb[y0:y1, x0:x1].astype(np.float32)
        c = _best_channel(ref_rgb[y0:y1, x0:x1], None if photos is None else photos[y0:y1, x0:x1] > 0, k)
        if ref[..., c].std() < 1.0:
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if (x1 - x0) * (y1 - y0) < 2500 * k * k:
            follow.append((wi, cx, cy, None))
            continue
        offs, own, corrs, cands, unsure = np.full((len(warped), 2), np.nan), {}, [], {}, False
        for ui, w_img in enumerate(warped):
            big = w_img[y0 - reach:y1 + reach, x0 - reach:x1 + reach, c].astype(np.float32)
            pk = _peaks(cv2.matchTemplate(big, ref[..., c], cv2.TM_CCOEFF_NORMED), 0.08, sup)
            corrs.append(pk[0][0])
            cands[ui] = [(lx - reach, ly - reach) for corr, (lx, ly) in pk if corr >= 0.6]
            unsure |= len(cands[ui]) > 1
            if pk[0][0] >= 0.6:
                own[ui] = cands[ui][0]
            if pk[0][0] >= 0.8:
                offs[ui] = cands[ui][0]
        if np.median(corrs) < 0.6:
            follow.append((wi, cx, cy, None))
        elif unsure:
            follow.append((wi, cx, cy, cands))
        else:
            found.append((cx, cy, offs))
            if reach > search:
                out[wi] = own
    for wi, cx, cy, cands in follow:
        near = [f for f in sorted(found, key=lambda f: np.hypot(f[0] - cx, f[1] - cy))[:5]
                if np.hypot(f[0] - cx, f[1] - cy) <= 200 * k]
        hints = {}
        for ui in range(len(warped)):
            o = np.array([f[2][ui] for f in near if np.isfinite(f[2][ui]).all()]).reshape(-1, 2)
            around = (float(np.median(o[:, 0])), float(np.median(o[:, 1]))) if len(o) >= 2 else None
            if cands is None:
                if around is not None:
                    hints[ui] = (round(around[0]), round(around[1]))
            elif cands.get(ui):  # the candidate that fits the blocks around it (or the design position)
                ax, ay = around or (0.0, 0.0)
                hints[ui] = min(cands[ui], key=lambda q: np.hypot(q[0] - ax, q[1] - ay))
        out[wi] = hints
    return out


def check_sheet(ref_rgb: np.ndarray, warped: list[np.ndarray], valid: list[np.ndarray], words: list[Word], dpi: int,
                params: TextParams, ignore: np.ndarray | None = None, up_mass: float = 1.0,
                up_excess: float = 0.25, photos: np.ndarray | None = None, wide_px: float = 0) -> SheetCheck:
    """Use the sheet's repetition: compare the ups with each other and build their combined print.

    Each block is found on every up and lined up. The pixel-wise median is the sheet's combined
    print: scanner noise averages out, and a fault on a minority of ups disappears from it. So
    - an up against the median finds one-off faults (hickey, broken character) very sensitively,
      because both sides share the same scanner, blur, ink and layout;
    - the design against the median (done by the caller) finds what is wrong on every up, such
      as a wrong plate, and reports it once.
    """
    s, k = dpi / 72.0, dpi / 300.0
    search = max(2, round(params.search_px * k))
    margin = round(params.margin_pt * s)
    H, W = ref_rgb.shape[:2]
    mass_px, sig = up_mass * k * k, params.blur_sigma * k
    area = 2 * np.pi * sig * sig
    rim = max(2, round(2 * k))
    near = max(2, round(TextParams().search_px * k))  # what check_text searches in the combined print
    combined: dict[int, np.ndarray] = {}
    placed: list[tuple[int, float, float]] = []
    up_flags: dict[int, list[TextFlag]] = {}
    wide = max(2 * search, round(wide_px * k))  # px; how far a block may sit from the design
    base_search, hints = search, _follow_neighbours(ref_rgb, warped, words, s, search, wide, margin, photos)
    found_at: dict[int, list[tuple[int, int, int, int, int, int]]] = {}  # up -> design box + where it printed
    block_at: dict[int, dict[int, tuple[int, int, int, int, int, int]]] = {}  # the same, by block
    hint_px = max(2, round(6 * k))
    for wi, wd in enumerate(words):
        x0, y0 = int(np.floor(wd.bbox[0] * s)) - margin, int(np.floor(wd.bbox[1] * s)) - margin
        x1, y1 = int(np.ceil(wd.bbox[2] * s)) + margin, int(np.ceil(wd.bbox[3] * s)) + margin
        if x0 - base_search < 0 or y0 - base_search < 0 or x1 + base_search > W or y1 + base_search > H:
            continue
        hint = hints.get(wi, {})
        search = base_search
        if hint and x0 - wide >= 0 and y0 - wide >= 0 and x1 + wide <= W and y1 + wide <= H:
            search = wide  # may lie beyond the normal reach: look where it (or the blocks around it) went
        ref = ref_rgb[y0:y1, x0:x1].astype(np.float32)
        soft_win = None if photos is None else photos[y0:y1, x0:x1] > 0
        c = _best_channel(ref_rgb[y0:y1, x0:x1], soft_win, k)
        R = ref[..., c]
        if R.std() < 1.0:
            continue
        stack, members, offs, corrs = [], [], [], []
        for ui, (w_img, v) in enumerate(zip(warped, valid)):
            if v[y0:y1, x0:x1].min() == 0:
                continue
            big = w_img[y0 - search:y1 + search, x0 - search:x1 + search]
            res = cv2.matchTemplate(big[..., c].astype(np.float32), R, cv2.TM_CCOEFF_NORMED)
            if search > base_search:  # near the hint, or the normal reach for an up without one
                keep = np.zeros(res.shape, bool)
                hx, hy = (hint[ui] if ui in hint else (0, 0))
                r = hint_px if ui in hint else base_search
                keep[max(0, hy + search - r):hy + search + r + 1, max(0, hx + search - r):hx + search + r + 1] = True
                res = np.where(keep, res, -1.0).astype(np.float32)
            _, corr, _, loc = cv2.minMaxLoc(res)
            ox, oy = _subpixel(res, *loc)
            M = _refine_affine(R, big[..., c].astype(np.float32), np.float32([[1, 0, ox], [0, 1, oy]]))
            stack.append(cv2.warpAffine(big, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REPLICATE))
            members.append(ui)
            corrs.append(float(corr))
            offs.append((float(M[0, 2]) - search, float(M[1, 2]) - search))
        if not stack:
            continue
        med = np.median(np.stack(stack), axis=0).astype(np.uint8)
        # Second pass: line every up up with the median itself, which is much closer than the design.
        Rm = med[..., c].astype(np.float32)
        padded = []
        for j, ui in enumerate(members):
            big = warped[ui][y0 - search:y1 + search, x0 - search:x1 + search]
            M = _refine_affine(Rm, big[..., c].astype(np.float32),
                               np.float32([[1, 0, offs[j][0] + search], [0, 1, offs[j][1] + search]]))
            stack[j] = cv2.warpAffine(big, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_REPLICATE)
            Mw = M.copy()
            Mw[:, 2] -= M[:, :2] @ np.float32([near, near])
            padded.append(cv2.warpAffine(big, Mw, (x1 - x0 + 2 * near, y1 - y0 + 2 * near),
                                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
        med = np.median(np.stack(stack), axis=0).astype(np.uint8)
        combined[wi] = np.median(np.stack(padded), axis=0).astype(np.uint8)
        placed.append((wi, float(np.median([o[0] for o in offs])), float(np.median([o[1] for o in offs]))))
        for j, ui in enumerate(members):
            dx, dy = round(offs[j][0]), round(offs[j][1])
            found_at.setdefault(ui, []).append((x0, y0, x1, y1, dx, dy))
            block_at.setdefault(ui, {})[wi] = (x0, y0, x1, y1, dx, dy)
        # Too few copies to tell which one is odd, or a block the print doesn't have at all (the
        # design check reports that): comparing empty paper between ups would only find noise.
        # (0.25: a block whose pieces moved apart still scores 0.3-0.5 and must stay checked.)
        if len(members) < 3 or float(np.median(corrs)) < 0.25:
            continue
        Rm = med[..., c].astype(np.float32)
        plain = Rm if soft_win is None or soft_win.mean() >= 0.5 else Rm[~soft_win]  # pictures don't set the levels
        contrast = max(float(np.percentile(plain, 97) - np.percentile(plain, 3)), 20.0)
        contrast_all = max(float(np.percentile(Rm, 97) - np.percentile(Rm, 3)), 20.0)
        ign = None if ignore is None else ignore[y0:y1, x0:x1] > 0
        for j, ui in enumerate(members):
            got = stack[j][..., c].astype(np.float32)
            diff = (got - Rm) / contrast  # + = lighter than the other ups
            gx = cv2.Sobel(Rm, cv2.CV_32F, 1, 0, ksize=3) / 8 / contrast
            gy = cv2.Sobel(Rm, cv2.CV_32F, 0, 1, ksize=3) / 8 / contrast
            allow = np.sqrt(gx * gx + gy * gy) * params.tolerance_px + up_excess
            for kind, sign in (("missing ink", 1), ("extra ink", -1)):
                v = np.maximum(sign * diff - allow, 0)
                if soft_win is not None and soft_win.any():  # pictures vary between ups (screening)
                    coarse = cv2.GaussianBlur(sign * (got - Rm) / contrast_all, (0, 0), 2 * k) - 0.35
                    v[soft_win] = np.maximum(coarse[soft_win], 0)
                v[:rim], v[-rim:], v[:, :rim], v[:, -rim:] = 0, 0, 0, 0
                if ign is not None:
                    v[ign] = 0
                local = cv2.GaussianBlur(v, (0, 0), sig) * area
                n, lab, st, _ = cv2.connectedComponentsWithStats((local >= mass_px).astype(np.uint8), connectivity=8)
                for i in range(1, n):
                    bx, by, bw, bh = (int(q) for q in st[i, :4])
                    if _explained_by_shift(Rm / contrast, got / contrast, allow, sign, (bx, by, bw, bh),
                                           mass_px, sig, area, k):
                        continue
                    f = _char_flag(kind, wd, s, x0, y0, bx, by, bw, bh, float(local[lab == i].max()) / (k * k), 1.0)
                    f.block, f.dx, f.dy = wi, round(offs[j][0]), round(offs[j][1])
                    up_flags.setdefault(ui, []).append(f)
    _drop_repeated(up_flags, len(warped), round(10 * k))
    px_mm = 25.4 / dpi
    for ui, fl in up_flags.items():
        fl = _dedupe(fl, [0] * len(fl), [Word("", "", [], (0, 0, 0, 0))], s)
        fl.sort(key=lambda f: (f.y, f.x))
        for i, f in enumerate(fl, 1):
            f.id, f.x_mm, f.y_mm = i, round(f.x * px_mm, 2), round(f.y * px_mm, 2)
        up_flags[ui] = fl
    return SheetCheck(combined, _moved(placed, words, s, dpi, params.moved_mm), up_flags, found_at, block_at)


def extra_print(ref_rgb: np.ndarray, warped: np.ndarray, mask: np.ndarray, ignore: np.ndarray | None, dpi: int,
                search_px: float, design_content: list[tuple[int, int, int, int, int, int]] | None = None) -> list[TextFlag]:
    """Printing where the design has nothing (a code, a stray word): the blocks come from the
    design, so they can't see this. Small dark text on a flat colour is also too faint for the
    blurred whole-image diff, so look for local contrast directly."""
    k = dpi / 300.0
    size = max(3, round(51 * k)) | 1

    def contrast(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return cv2.absdiff(g, cv2.medianBlur(g, size))

    zone = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, round(25 * k)) | 1,) * 2))
    pad = max(3, round(2 * search_px * k)) | 1  # design content can be printed up to search_px away
    near_design = cv2.dilate((contrast(ref_rgb) > 25).astype(np.uint8), np.ones((pad, pad), np.uint8))
    zone[near_design > 0] = 0
    if ignore is not None:
        zone[cv2.dilate(ignore, np.ones((max(3, round(9 * k)) | 1,) * 2, np.uint8)) > 0] = 0
    for x0, y0, x1, y1, dx, dy in design_content or []:  # design blocks found away from their design position
        zone[max(0, y0 + dy):max(0, y1 + dy), max(0, x0 + dx):max(0, x1 + dx)] = 0
    ink = (contrast(warped) > 35).astype(np.uint8)
    ink[zone == 0] = 0
    grouped = cv2.dilate(ink, np.ones((max(1, round(9 * k)), max(1, round(15 * k))), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in st[i, :4])
        area = int(ink[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i].sum())
        if area >= round(6 * k * k):
            out.append(TextFlag(0, "extra ink", "", "", "", x, y, w, h, float(area) / (k * k), 1.0,
                                round(x * 25.4 / dpi, 2), round(y * 25.4 / dpi, 2)))
    return out


def _drop_repeated(up_flags: dict[int, list[TextFlag]], n_ups: int, near: int) -> None:
    """A spot flagged on half the ups or more isn't a one-up fault: the median there is just one
    of two common looks (e.g. the fading end of a gradient line). The design check still covers it."""
    every = [(ui, f) for ui, fl in up_flags.items() for f in fl]
    for ui, fl in list(up_flags.items()):
        kept = []
        for f in fl:
            cx, cy = f.x + f.w / 2, f.y + f.h / 2
            others = {u for u, g in every if abs(g.x + g.w / 2 - cx) <= near and abs(g.y + g.h / 2 - cy) <= near}
            if 2 * len(others) < n_ups:
                kept.append(f)
        up_flags[ui] = kept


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
