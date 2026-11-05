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


@pytest.fixture(scope="module")
def sheet(tmp_path_factory, samples: Path) -> Path:
    """2 x 3 ups, second row head-to-head (180°), up 5 printed from the defective artwork."""
    import cv2
    import numpy as np

    sys.path.insert(0, str(ROOT / "scripts"))
    import make_sample
    from printinspect.imageio import imwrite, rasterize_pdf

    out = tmp_path_factory.mktemp("sheet")
    make_sample.make_pdf(out / "bad.pdf", defects=True)
    good = rasterize_pdf(samples / "reference.pdf", 300)
    bad = rasterize_pdf(out / "bad.pdf", 300)
    h, w = good.shape[:2]
    gut = 36
    for name, bad_index in (("sheet_clean.png", None), ("sheet_defect.png", 5)):
        canvas = np.full((2 * h + 3 * gut, 3 * w + 4 * gut, 3), 255, np.uint8)
        for i in range(6):
            r, c = divmod(i, 3)
            art = bad if i + 1 == bad_index else good
            if r == 1:
                art = cv2.rotate(art, cv2.ROTATE_180)
            y, x = gut + r * (h + gut), gut + c * (w + gut)
            canvas[y:y + h, x:x + w] = art
        imwrite(out / name, cv2.cvtColor(make_sample.simulate_scan(canvas, 4), cv2.COLOR_RGB2BGR))
    return out


def test_sheet_finds_every_up_and_fails_only_the_bad_one(samples: Path, sheet: Path, tmp_path: Path) -> None:
    code = main([str(samples / "reference.pdf"), str(sheet / "sheet_defect.png"), "-o", str(tmp_path),
                 "--sheet", "--ups", "6"])
    res = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert code == 1
    ups = res["sheet"]["ups"]
    assert len(ups) == 6 and not res["sheet"]["problems"]
    assert [u["rotation"] for u in ups] == [0, 0, 0, 180, 180, 180]
    assert [u["index"] for u in ups if u["status"] != "pass"] == [5]
    assert {(f["up"], f["word"]) for f in res["text"]["flags"]} == {(5, "Cream"), (5, "120")}
    assert (tmp_path / "heatmap_preview.jpg").exists() and (tmp_path / "up5_heatmap_preview.jpg").exists()


def test_sheet_clean_passes_and_wrong_up_count_fails(samples: Path, sheet: Path, tmp_path: Path) -> None:
    ref, scan = str(samples / "reference.pdf"), str(sheet / "sheet_clean.png")
    assert main([ref, scan, "-o", str(tmp_path / "a"), "--sheet", "--ups", "6"]) == 0
    assert main([ref, scan, "-o", str(tmp_path / "b"), "--sheet", "--ups", "8"]) == 1
    res = json.loads((tmp_path / "b" / "result.json").read_text(encoding="utf-8"))
    assert res["sheet"]["problems"] == ["expected 8 ups on the sheet, found 6"]


@pytest.fixture(scope="module")
def outlined(tmp_path_factory) -> Path:
    """Like a real prepress page: a table above the carton, a dieline, text as shapes (no text layer),
    and a sheet of 4 upside-down ups where up 2 has a hickey and every up has an unexpected code."""
    import cv2
    import numpy as np
    import pymupdf

    from printinspect.imageio import imwrite, rasterize_pdf

    out = tmp_path_factory.mktemp("outlined")
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=360)
    page.draw_rect(pymupdf.Rect(10, 10, 390, 40), color=(0, 0, 0), width=1)  # colour table
    page.draw_rect(pymupdf.Rect(40, 70, 360, 340), color=(0.14, 0.12, 0.12), fill=(0, 0.6, 0.3), width=0.5)
    rng = np.random.default_rng(3)
    for row in range(9):  # "text": rows of small dark shapes
        x = 60.0
        while x < 300:
            w = float(rng.uniform(2, 6))
            page.draw_rect(pymupdf.Rect(x, 90 + row * 18, x + w, 98 + row * 18), color=None, fill=(0.1, 0.1, 0.1))
            x += w + float(rng.uniform(2, 4))
    doc.save(out / "design.pdf")
    art = rasterize_pdf(out / "design.pdf", 300)
    y0, y1, x0, x1 = round(70 * 300 / 72), round(340 * 300 / 72), round(40 * 300 / 72), round(360 * 300 / 72)
    carton = art[y0:y1, x0:x1].copy()
    # the code: printed on every up in the empty lower right corner, never in the design
    cv2.putText(carton, "FS462", (carton.shape[1] - 170, carton.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2)
    h, w = carton.shape[:2]
    sheet = np.full((2 * h + 90, 2 * w + 90, 3), 255, np.uint8)
    for i in range(4):
        up = carton.copy()
        if i == 1:
            cv2.circle(up, (w // 2 + 100, h - 70), 4, (235, 235, 235), -1)  # hickey on up 2
        r, c = divmod(i, 2)
        sheet[30 + r * (h + 30):30 + r * (h + 30) + h, 30 + c * (w + 30):30 + c * (w + 30) + w] = cv2.rotate(up, cv2.ROTATE_180)
    sheet = cv2.GaussianBlur(sheet, (0, 0), 0.8)
    imwrite(out / "sheet.png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return out


def test_outlined_design_on_a_sheet(outlined: Path, tmp_path: Path) -> None:
    code = main([str(outlined / "design.pdf"), str(outlined / "sheet.png"), "-o", str(tmp_path), "--sheet", "--ups", "4"])
    res = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert code == 1
    assert res["sheet"]["found_ups"] == 4 and all(u["rotation"] == 180 for u in res["sheet"]["ups"])
    assert res["text"]["live_words"] == 0 and res["text"]["words"] > 5  # blocks from the image
    assert res["design_area"]["dieline_ignored"]
    extra = [f for f in res["text"]["flags"] if f["kind"] == "extra print"]
    assert {f["up"] for f in extra} == {0, 2}, extra  # the code once for all ups; the hickey on up 2


def test_expected_area_is_not_flagged_and_is_listed(outlined: Path, tmp_path: Path) -> None:
    ref, scan = str(outlined / "design.pdf"), str(outlined / "sheet.png")
    main([ref, scan, "-o", str(tmp_path / "a"), "--sheet", "--ups", "4"])
    res = json.loads((tmp_path / "a" / "result.json").read_text(encoding="utf-8"))
    code = next(f for f in res["text"]["flags"] if f["kind"] == "extra print" and f["up"] == 0)
    mm = 25.4 / res["dpi"]
    area = {"x_mm": code["x"] * mm, "y_mm": code["y"] * mm, "w_mm": code["w"] * mm, "h_mm": code["h"] * mm}
    (tmp_path / "expected.json").write_text(json.dumps([area]), encoding="utf-8")
    assert main([ref, scan, "-o", str(tmp_path / "b"), "--sheet", "--ups", "4", "--expected", str(tmp_path / "expected.json")]) == 1
    res = json.loads((tmp_path / "b" / "result.json").read_text(encoding="utf-8"))
    extra = [f for f in res["text"]["flags"] if f["kind"] == "extra print"]
    assert {f["up"] for f in extra} == {2}, extra  # the code is accepted; the hickey still fails up 2
    assert len(res["expected_areas"]) == 1


def test_channel_shows_black_text_on_green_beside_white():
    import numpy as np
    from printinspect.text import _best_channel
    a = np.zeros((120, 200, 3), np.uint8)
    a[:] = (0, 150, 70)
    a[:, 120:] = 255  # white beside the green gives red the widest range
    a[40:80, 20:100] = (35, 31, 32)
    assert _best_channel(a, None, 1.0) == 1


def test_shift_explains_edges_but_not_missing_ink():
    import numpy as np
    from printinspect.text import _explained_by_shift
    want = np.zeros((80, 80), np.float32)
    want[20:60, 20:30] = 1
    want[30:34, 50:54] = 1
    shifted = np.roll(want, 2, axis=1)
    allow = np.full(want.shape, 0.1, np.float32)
    assert _explained_by_shift(want, shifted, allow, 1, (30, 20, 2, 40), 0.4, 0.8, 4.0, 1.0)
    gone = want.copy()
    gone[30:34, 50:54] = 0
    assert not _explained_by_shift(want, gone, allow, -1, (50, 30, 4, 4), 0.4, 0.8, 4.0, 1.0)


def test_scan_dpi_is_read_from_the_file(tmp_path):
    from PIL import Image
    from printinspect.cli import _file_dpi
    p = tmp_path / "scan.tif"
    Image.new("RGB", (20, 20), "white").save(p, dpi=(300, 300))
    assert _file_dpi(p) == 300
    Image.new("RGB", (20, 20), "white").save(tmp_path / "plain.png")
    assert _file_dpi(tmp_path / "plain.png") is None
