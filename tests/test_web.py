"""Web app: upload -> background job -> result page."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from printinspect.web.app import create_app  # noqa: E402


@pytest.fixture(scope="module")
def samples(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("samples")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample.py"), "--out", str(out)], check=True)
    return out


@pytest.fixture()
def client(tmp_path: Path):
    with TestClient(create_app(tmp_path / "data")) as c:
        yield c


def _submit(client: TestClient, ref: Path, scan: Path, **form) -> str:
    with ref.open("rb") as r, scan.open("rb") as s:
        resp = client.post("/jobs", files={"reference": (ref.name, r), "scan": (scan.name, s)},
                           data={"mode": "scanner", **form}, follow_redirects=False)
    assert resp.status_code == 303, resp.text
    return resp.headers["location"].rsplit("/", 1)[-1]


def _wait(client: TestClient, job_id: str, timeout: float = 120) -> None:
    t0 = time.time()
    while client.get(f"/jobs/{job_id}/status").json()["active"]:
        assert time.time() - t0 < timeout, "job did not finish"
        time.sleep(0.5)


def test_defect_job_end_to_end(client: TestClient, samples: Path) -> None:
    job_id = _submit(client, samples / "reference.pdf", samples / "scan_defects.tif", name="Defect test")
    _wait(client, job_id)
    page = client.get(f"/jobs/{job_id}")
    assert page.status_code == 200
    assert "2 text errors and 4 other differences to check" in page.text
    assert "&#34;Cream&#34;: characters &#34;ea&#34; printed differently" in page.text
    assert client.get(f"/jobs/{job_id}/out/heatmap_preview.jpg").status_code == 200
    assert client.get(f"/jobs/{job_id}/out/crops/region_1.jpg").status_code == 200
    assert client.get(f"/jobs/{job_id}/out/crops/text_1.jpg").status_code == 200
    assert "Defect test" in client.get("/").text


def test_clean_job_passes_and_rerun(client: TestClient, samples: Path) -> None:
    job_id = _submit(client, samples / "reference.pdf", samples / "scan_clean.tif")
    _wait(client, job_id)
    assert "No differences found" in client.get(f"/jobs/{job_id}").text
    resp = client.post(f"/jobs/{job_id}/rerun", data={"mode": "scanner", "threshold": "8"}, follow_redirects=False)
    new_id = resp.headers["location"].rsplit("/", 1)[-1]
    assert new_id != job_id
    _wait(client, new_id)
    assert client.app.state.store.get(new_id).settings["threshold"] == 8.0


def test_rejects_bad_upload_and_path_traversal(client: TestClient, samples: Path, tmp_path: Path) -> None:
    bad = tmp_path / "notes.txt"
    bad.write_text("x")
    with bad.open("rb") as b, (samples / "scan_clean.tif").open("rb") as s:
        r = client.post("/jobs", files={"reference": ("notes.txt", b), "scan": ("scan.tif", s)})
    assert r.status_code == 400
    job_id = _submit(client, samples / "reference.pdf", samples / "scan_clean.tif")
    assert client.get(f"/jobs/{job_id}/out/../../../printinspect.db").status_code == 404


def test_delete(client: TestClient, samples: Path) -> None:
    job_id = _submit(client, samples / "reference.pdf", samples / "scan_clean.tif")
    _wait(client, job_id)
    assert client.post(f"/jobs/{job_id}/delete", follow_redirects=False).status_code == 303
    assert client.get(f"/jobs/{job_id}").status_code == 404


def test_pdf_as_second_file(client: TestClient, samples: Path) -> None:
    job_id = _submit(client, samples / "reference.pdf", samples / "reference.pdf", name="PDF vs PDF")
    _wait(client, job_id)
    page = client.get(f"/jobs/{job_id}").text
    assert "No differences found" in page
    assert "PDF vs PDF mode" in page


def test_sheet_job_shows_each_up(client: TestClient, samples: Path, tmp_path: Path) -> None:
    import cv2
    import numpy as np

    sys.path.insert(0, str(ROOT / "scripts"))
    import make_sample
    from printinspect.imageio import imwrite, rasterize_pdf

    make_sample.make_pdf(tmp_path / "bad.pdf", defects=True)
    good, bad = rasterize_pdf(samples / "reference.pdf", 300), rasterize_pdf(tmp_path / "bad.pdf", 300)
    gap = np.full((good.shape[0], 40, 3), 255, np.uint8)
    imwrite(tmp_path / "sheet.png", cv2.cvtColor(make_sample.simulate_scan(np.hstack([good, gap, bad]), 5),
                                                  cv2.COLOR_RGB2BGR))
    job_id = _submit(client, samples / "reference.pdf", tmp_path / "sheet.png", dpi="600", ups="2")  # nothing says it is a sheet; wrong DPI
    _wait(client, job_id, timeout=240)
    page = client.get(f"/jobs/{job_id}").text
    assert "Ups on the sheet" in page and "Found 2 ups (expected 2)" in page
    assert "it was scanned at 300 DPI, not 600" in page
    assert "Up 2 · T1" in page and "Up 1 · T" not in page
    assert client.get(f"/jobs/{job_id}/out/crops/up2_text_1.jpg").status_code == 200


def test_mark_expected_applies_on_rerun_and_can_be_removed(client: TestClient, samples: Path) -> None:
    job_id = _submit(client, samples / "reference.pdf", samples / "scan_defects.tif")
    _wait(client, job_id)
    before = client.get(f"/jobs/{job_id}").text.count("Mark as expected")
    assert before > 1
    assert client.post(f"/jobs/{job_id}/expected", data={"source": "region", "index": 0}, follow_redirects=False).status_code == 303
    assert client.post(f"/jobs/{job_id}/expected", data={"source": "region", "index": 999}).status_code == 400
    assert "run again to apply" in client.get(f"/jobs/{job_id}").text
    new_id = client.post(f"/jobs/{job_id}/rerun", data={"mode": "scanner"}, follow_redirects=False).headers["location"].rsplit("/", 1)[-1]
    _wait(client, new_id)
    page = client.get(f"/jobs/{new_id}").text
    assert "Marked as expected: not checked" in page and "run again to apply" not in page
    assert page.count("Mark as expected") == before - 1
    job = client.app.state.store.get(new_id)
    area = client.app.state.store.expected(job)[0]["id"]
    client.post(f"/jobs/{new_id}/expected/{area}/delete")
    assert client.app.state.store.expected(job) == []
