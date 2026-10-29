"""End-to-end tests on synthetic samples (see scripts/make_sample.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from printinspect.cli import main  # noqa: E402


@pytest.fixture(scope="module")
def samples(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("samples")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample.py"), "--out", str(out)], check=True)
    return out


def _overlaps(r: dict, g: dict, pad: int = 10) -> bool:
    return not (r["x"] > g["x"] + g["w"] + pad or r["x"] + r["w"] < g["x"] - pad
                or r["y"] > g["y"] + g["h"] + pad or r["y"] + r["h"] < g["y"] - pad)


def test_clean_scan_passes(samples: Path, tmp_path: Path) -> None:
    code = main([str(samples / "reference.pdf"), str(samples / "scan_clean.tif"), "-o", str(tmp_path)])
    res = json.loads((tmp_path / "result.json").read_text())
    assert code == 0, res["regions"]
    assert res["status"] == "pass"
    assert (tmp_path / "heatmap.png").exists()


def test_defects_flagged(samples: Path, tmp_path: Path) -> None:
    code = main([str(samples / "reference.pdf"), str(samples / "scan_defects.tif"), "-o", str(tmp_path)])
    res = json.loads((tmp_path / "result.json").read_text())
    assert code == 1
    gt = [g for g in json.loads((samples / "defects.json").read_text()) if g["kind"] == "content"]
    regions = res["regions"]
    missed = [g["name"] for g in gt if not any(_overlaps(r, g) for r in regions)]
    assert not missed, f"missed defects: {missed}"
    false_pos = [r for r in regions if not any(_overlaps(r, g) for g in gt)]
    assert not false_pos, f"false positives: {false_pos}"


def test_text_check_names_the_wrong_characters(samples: Path, tmp_path: Path) -> None:
    main([str(samples / "reference.pdf"), str(samples / "scan_defects.tif"), "-o", str(tmp_path)])
    text = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["text"]
    assert text["words"] > 40 and not text["unchecked"]
    got = {(f["word"], f["chars"]) for f in text["flags"]}
    assert got == {("Cream", "ea"), ("120", "2")}  # printed "Craem" and "150"


def test_text_check_clean_scan_has_no_text_flags(samples: Path, tmp_path: Path) -> None:
    main([str(samples / "reference.pdf"), str(samples / "scan_clean.tif"), "-o", str(tmp_path)])
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["text"]["flags"] == []


def test_text_check_catches_missing_decimal_point(tmp_path: Path) -> None:
    """A 5 pt "0.5" printed as "0 5" must fail (the planted-defect benchmark in miniature)."""
    import cv2
    import numpy as np
    import pymupdf

    sys.path.insert(0, str(ROOT / "scripts"))
    import make_sample
    from printinspect.imageio import imwrite, rasterize_pdf

    doc = pymupdf.open()
    page = doc.new_page(width=300, height=120)
    page.insert_text((20, 40), "SUPREME BISCUITS", fontsize=20, fontname="hebo")
    page.insert_text((20, 70), "Paracetamol 500 mg. Dose 0.5 ml per kg", fontsize=5, fontname="helv")
    doc.save(tmp_path / "ref.pdf")
    hi = rasterize_pdf(tmp_path / "ref.pdf", 600)
    r = page.search_for("0.5")[0]
    s = 600 / 72  # blank the middle third of "0.5" (the point) in the artwork, then "scan" it
    hi[int(r.y0 * s):int(r.y1 * s), int((r.x0 + r.width * 0.36) * s):int((r.x0 + r.width * 0.62) * s)] = 255
    for name, img in (("clean.png", rasterize_pdf(tmp_path / "ref.pdf", 600)), ("bad.png", hi)):
        scan = make_sample.simulate_scan(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 3)
        imwrite(tmp_path / name, cv2.cvtColor(scan, cv2.COLOR_RGB2BGR))
    assert main([str(tmp_path / "ref.pdf"), str(tmp_path / "clean.png"), "-o", str(tmp_path / "c")]) == 0
    assert main([str(tmp_path / "ref.pdf"), str(tmp_path / "bad.png"), "-o", str(tmp_path / "b")]) == 1
    flags = json.loads((tmp_path / "b" / "result.json").read_text(encoding="utf-8"))["text"]["flags"]
    assert any(f["word"] == "0.5" and "." in f["chars"] for f in flags), flags


def test_metrics_logged(samples: Path, tmp_path: Path) -> None:
    main([str(samples / "reference.pdf"), str(samples / "scan_clean.tif"), "-o", str(tmp_path)])
    m = json.loads((tmp_path / "result.json").read_text())["metrics"]
    assert m["peak_rss_mb"] > 0
    assert {s["name"] for s in m["stages"]} >= {"load_ref", "load_scan", "align", "diff", "render"}
    assert "peak" in (tmp_path / "run.log").read_text()


def test_unrelated_image_errors(samples: Path, tmp_path: Path) -> None:
    import numpy as np
    import cv2
    noise = (np.random.default_rng(0).random((1000, 1300, 3)) * 255).astype("uint8")
    cv2.imwrite(str(tmp_path / "noise.png"), noise)
    code = main([str(samples / "reference.pdf"), str(tmp_path / "noise.png"), "-o", str(tmp_path / "o")])
    assert code == 2
    assert json.loads((tmp_path / "o" / "result.json").read_text())["status"] == "error"


@pytest.fixture(scope="module")
def pdf_pair(tmp_path_factory) -> Path:
    """Our design PDF, plus the client's version with defects on a larger page (margin)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_sample
    import pymupdf

    out = tmp_path_factory.mktemp("pdfpdf")
    make_sample.make_pdf(out / "ours.pdf", defects=False)
    make_sample.make_pdf(out / "_errors.pdf", defects=True)
    for name, srcname in (("client_clean.pdf", "ours.pdf"), ("client_errors.pdf", "_errors.pdf")):
        src = pymupdf.open(out / srcname)
        r = src[0].rect
        doc = pymupdf.open()
        page = doc.new_page(width=r.width + 60, height=r.height + 40)
        page.show_pdf_page(pymupdf.Rect(25.3, 15.7, 25.3 + r.width, 15.7 + r.height), src, 0)
        doc.save(out / name)
    return out


def test_pdf_vs_pdf_clean_passes(pdf_pair: Path, tmp_path: Path) -> None:
    code = main([str(pdf_pair / "ours.pdf"), str(pdf_pair / "client_clean.pdf"), "-o", str(tmp_path)])
    res = json.loads((tmp_path / "result.json").read_text())
    assert res["mode"] == "digital"
    assert code == 0, res["regions"]


def test_pdf_vs_pdf_catches_content_and_colour(pdf_pair: Path, tmp_path: Path) -> None:
    code = main([str(pdf_pair / "ours.pdf"), str(pdf_pair / "client_errors.pdf"), "-o", str(tmp_path)])
    res = json.loads((tmp_path / "result.json").read_text())
    assert code == 1
    assert len(res["regions"]) == 5  # 4 content defects + the panel colour shift
    assert sorted(f["word"] for f in res["text"]["flags"]) == ["120", "Cream"]
    # colour-shifted red panel is at roughly x 83-833, y 1042-1292 (300 dpi)
    assert any(r["x"] < 833 and r["x"] + r["w"] > 83 and r["y"] < 1292 and r["y"] + r["h"] > 1042
               for r in res["regions"])
