"""Background worker: runs one inspection at a time, each in its own process.

A separate process per job means memory is fully returned to the OS after every
job (important on the 16 GB production PC) and a crash can't take down the app.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
from datetime import datetime

from .store import Store

log = logging.getLogger(__name__)

JOB_TIMEOUT_S = 20 * 60  # a full 600 DPI sheet takes about 3 min; far longer means something is wrong


def build_command(store: Store, job_id: str) -> list[str]:
    job = store.get(job_id)
    d = store.job_dir(job_id)
    s = job.settings
    cmd = [sys.executable, "-m", "printinspect", str(d / job.ref_file), str(d / job.scan_file),
           "-o", str(d / "out"), "--save-crops",
           "--page", str(s.get("page", 0)), "--scan-page", str(s.get("scan_page", 0)),
           "--dpi", str(s.get("dpi", 300))]
    expected = store.expected_path(job)
    if expected.exists():
        cmd += ["--expected", str(expected)]
    if s.get("mode") == "photo":
        cmd.append("--photo")
    if s.get("layout") == "single":
        cmd.append("--single")
    elif s.get("layout") == "sheet" or s.get("sheet"):  # "sheet": jobs queued by an older version
        cmd.append("--sheet")
    if s.get("ups"):
        cmd += ["--ups", str(s["ups"])]
    for key, flag in (("threshold", "--threshold"), ("min_area", "--min-area")):
        if s.get(key) is not None:
            cmd += [flag, str(s[key])]
    return cmd


class Worker(threading.Thread):
    def __init__(self, store: Store) -> None:
        super().__init__(daemon=True, name="inspection-worker")
        self.store = store
        self.q: queue.Queue[str] = queue.Queue()

    def start(self) -> None:
        # Jobs interrupted by an app restart go back in the queue.
        for job_id in self.store.ids_with_status("running"):
            self.store.update(job_id, status="queued")
        for job_id in self.store.ids_with_status("queued"):
            self.q.put(job_id)
        super().start()

    def submit(self, job_id: str) -> None:
        self.q.put(job_id)

    def run(self) -> None:
        while True:
            job_id = self.q.get()
            try:
                self._run_job(job_id)
            except Exception as e:  # never let the worker thread die
                log.exception("job %s crashed", job_id)
                self.store.update(job_id, status="error", error=f"internal error: {e}",
                                  finished_at=datetime.now().isoformat(timespec="seconds"))

    def _run_job(self, job_id: str) -> None:
        job = self.store.get(job_id)
        if job is None or job.status != "queued":  # deleted or already handled
            return
        self.store.update(job_id, status="running")
        out = self.store.job_dir(job_id) / "out"
        out.mkdir(parents=True, exist_ok=True)
        cmd = build_command(self.store, job_id)
        log.info("job %s: %s", job_id, " ".join(cmd))
        try:
            # PYTHONUTF8: Windows pipes default to cp1252, which can't encode "ΔE" in the log.
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=JOB_TIMEOUT_S,
                                  encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"})
            stderr = proc.stderr
        except subprocess.TimeoutExpired:
            stderr = f"timed out after {JOB_TIMEOUT_S // 60} min"

        fields: dict = {"finished_at": datetime.now().isoformat(timespec="seconds")}
        result_path = out / "result.json"
        if result_path.exists():
            res = json.loads(result_path.read_text(encoding="utf-8"))
            fields.update(status=res.get("status", "error"), region_count=res.get("region_count"),
                          seconds=res["metrics"]["total_seconds"], peak_mb=res["metrics"]["peak_rss_mb"],
                          error=res.get("error"))
        else:
            fields.update(status="error", error=(stderr or "no result produced")[-2000:])
        if self.store.get(job_id) is not None:  # may have been deleted meanwhile
            self.store.update(job_id, **fields)
        log.info("job %s finished: %s", job_id, fields["status"])
