"""FastAPI app: upload a design + scan, run an inspection, review the result."""

from __future__ import annotations

import json
import shutil
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .. import __version__
from .store import Job, Store
from .worker import Worker

HERE = Path(__file__).resolve().parent
REF_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".heic", ".heif"}
SCAN_EXT = REF_EXT  # a PDF here = digital PDF-vs-PDF comparison


def _fmt_time(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        t = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    return t.strftime("%d %b %Y, %H:%M")


def _created_iso(job_id: str) -> str:
    return datetime.strptime(job_id[:15], "%Y%m%d-%H%M%S").isoformat(timespec="seconds")


def _optional_number(v: str | None, cast):
    v = (v or "").strip()
    if not v:
        return None
    try:
        return cast(v)
    except ValueError:
        raise HTTPException(400, f"not a number: {v!r}")


def create_app(data_dir: Path, start_worker: bool = True) -> FastAPI:
    store = Store(data_dir)
    worker = Worker(store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_worker:
            worker.start()
        yield

    app = FastAPI(title="Print Inspection", version=__version__, lifespan=lifespan)
    app.state.store, app.state.worker = store, worker
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters["when"] = _fmt_time
    templates.env.globals["version"] = __version__

    def _get_job(job_id: str) -> Job:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return job

    def _save_upload(upload: UploadFile, allowed: set[str], dest_stem: Path) -> tuple[str, str]:
        name = Path(upload.filename or "").name
        ext = Path(name).suffix.lower()
        if ext not in allowed:
            raise HTTPException(400, f"{name or 'file'}: unsupported type (allowed: {', '.join(sorted(allowed))})")
        dest = dest_stem.with_suffix(ext)
        with dest.open("wb") as f:
            shutil.copyfileobj(upload.file, f, length=1024 * 1024)
        return name, dest.name

    def _settings(mode: str, page: str, dpi: str, threshold: str, min_area: str, scan_page: str = "1",
                  layout: str = "single", ups: str = "") -> dict:
        if mode not in ("scanner", "photo"):
            raise HTTPException(400, "mode must be scanner or photo")
        if layout not in ("single", "sheet"):
            raise HTTPException(400, "layout must be single or sheet")
        page_n = _optional_number(page, int) or 1
        return {
            "mode": mode,
            "page": max(0, page_n - 1),  # UI is 1-based
            "scan_page": max(0, (_optional_number(scan_page, int) or 1) - 1),
            "dpi": _optional_number(dpi, int) or 300,
            "threshold": _optional_number(threshold, float),
            "min_area": _optional_number(min_area, int),
            "sheet": layout == "sheet",
            "ups": _optional_number(ups, int) if layout == "sheet" else None,
        }

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        jobs = store.list()
        return templates.TemplateResponse(request, "index.html", {"jobs": jobs})

    @app.get("/partials/jobs", response_class=HTMLResponse)
    def jobs_partial(request: Request):
        return templates.TemplateResponse(request, "_jobs.html", {"jobs": store.list()})

    @app.post("/jobs")
    def create_job(
        reference: UploadFile = File(...),
        scan: UploadFile = File(...),
        name: str = Form(""),
        mode: str = Form("scanner"),
        page: str = Form("1"),
        dpi: str = Form("300"),
        threshold: str = Form(""),
        min_area: str = Form(""),
        scan_page: str = Form("1"),
        layout: str = Form("single"),
        ups: str = Form(""),
    ):
        settings = _settings(mode, page, dpi, threshold, min_area, scan_page, layout, ups)
        job_id = store.new_id()
        d = store.job_dir(job_id)
        d.mkdir(parents=True)
        try:
            ref_name, ref_file = _save_upload(reference, REF_EXT, d / "reference")
            scan_name, scan_file = _save_upload(scan, SCAN_EXT, d / "scan")
        except HTTPException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        job = Job(id=job_id, created_at=_created_iso(job_id), name=name.strip() or Path(scan_name).stem,
                  ref_name=ref_name, scan_name=scan_name, ref_file=ref_file, scan_file=scan_file,
                  settings=settings)
        store.create(job)
        worker.submit(job_id)
        return RedirectResponse(f"/jobs/{job_id}", status_code=303)

    @app.post("/jobs/{job_id}/rerun")
    def rerun_job(job_id: str, mode: str = Form("scanner"), page: str = Form("1"), dpi: str = Form("300"),
                  threshold: str = Form(""), min_area: str = Form(""), scan_page: str = Form("1"),
                  layout: str = Form("single"), ups: str = Form("")):
        src = _get_job(job_id)
        settings = _settings(mode, page, dpi, threshold, min_area, scan_page, layout, ups)
        new_id = store.new_id()
        d = store.job_dir(new_id)
        d.mkdir(parents=True)
        for f in (src.ref_file, src.scan_file):
            shutil.copy2(store.job_dir(job_id) / f, d / f)
        job = Job(id=new_id, created_at=_created_iso(new_id), name=src.name, ref_name=src.ref_name,
                  scan_name=src.scan_name, ref_file=src.ref_file, scan_file=src.scan_file, settings=settings)
        store.create(job)
        worker.submit(new_id)
        return RedirectResponse(f"/jobs/{new_id}", status_code=303)

    @app.get("/jobs/{job_id}", response_class=HTMLResponse)
    def job_page(request: Request, job_id: str):
        job = _get_job(job_id)
        out = store.job_dir(job_id) / "out"
        result, log_text = None, ""
        if (out / "result.json").exists() and not job.active:
            result = json.loads((out / "result.json").read_text(encoding="utf-8"))
        if (out / "run.log").exists():
            log_text = (out / "run.log").read_text(encoding="utf-8", errors="replace")
        expected = store.expected(job) if (store.job_dir(job_id) / job.ref_file).exists() else []
        return templates.TemplateResponse(request, "job.html", {"job": job, "result": result, "log": log_text,
                                                                "expected": expected})

    @app.post("/jobs/{job_id}/expected")
    def mark_expected(job_id: str, source: str = Form(...), index: int = Form(...)):
        """Mark a flag from this job's result as an intended difference for this design."""
        job = _get_job(job_id)
        result = json.loads((store.job_dir(job_id) / "out" / "result.json").read_text(encoding="utf-8"))
        items = result.get("regions", []) if source == "region" else result.get("text", {}).get("flags", [])
        if source not in ("region", "text") or not 0 <= index < len(items):
            raise HTTPException(400, "no such flag")
        f = items[index]
        if f.get("up"):  # a fault on one up is never "intended"
            raise HTTPException(400, "only differences found on all ups can be marked as expected")
        mm = 25.4 / result["dpi"]
        areas = store.expected(job)
        areas.append({"id": store.new_id(), "x_mm": round(f["x"] * mm, 2), "y_mm": round(f["y"] * mm, 2),
                      "w_mm": round(f["w"] * mm, 2), "h_mm": round(f["h"] * mm, 2),
                      "what": f.get("message", "Other difference"), "job": job.name,
                      "marked_at": datetime.now().isoformat(timespec="seconds")})
        store.save_expected(job, areas)
        return RedirectResponse(f"/jobs/{job_id}#expected", status_code=303)

    @app.post("/jobs/{job_id}/expected/{area_id}/delete")
    def unmark_expected(job_id: str, area_id: str):
        job = _get_job(job_id)
        store.save_expected(job, [a for a in store.expected(job) if a["id"] != area_id])
        return RedirectResponse(f"/jobs/{job_id}#expected", status_code=303)

    @app.get("/jobs/{job_id}/status")
    def job_status(job_id: str):
        job = _get_job(job_id)
        return {"status": job.status, "active": job.active}

    @app.get("/jobs/{job_id}/out/{path:path}")
    def job_file(job_id: str, path: str):
        _get_job(job_id)
        base = (store.job_dir(job_id) / "out").resolve()
        target = (base / path).resolve()
        if base not in target.parents or not target.is_file():
            raise HTTPException(404)
        return FileResponse(target)

    @app.get("/jobs/{job_id}/input/{which}")
    def job_input(job_id: str, which: str):
        job = _get_job(job_id)
        if which not in ("reference", "scan"):
            raise HTTPException(404)
        f = job.ref_file if which == "reference" else job.scan_file
        name = job.ref_name if which == "reference" else job.scan_name
        return FileResponse(store.job_dir(job_id) / f, filename=name)

    @app.post("/jobs/{job_id}/delete")
    def delete_job(job_id: str):
        job = _get_job(job_id)
        if job.status == "running":
            raise HTTPException(409, "job is running; wait for it to finish")
        store.delete(job_id)
        shutil.rmtree(store.job_dir(job_id), ignore_errors=True)
        return RedirectResponse("/", status_code=303)

    return app
