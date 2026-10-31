"""Job records in SQLite; each job's files live in <data>/jobs/<id>/."""

from __future__ import annotations

import json
import hashlib
import secrets
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id           TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    name         TEXT NOT NULL,
    ref_name     TEXT NOT NULL,
    scan_name    TEXT NOT NULL,
    ref_file     TEXT NOT NULL,
    scan_file    TEXT NOT NULL,
    settings     TEXT NOT NULL,
    status       TEXT NOT NULL,          -- queued | running | pass | fail | error
    region_count INTEGER,
    seconds      REAL,
    peak_mb      REAL,
    error        TEXT,
    finished_at  TEXT
);
"""

ACTIVE = ("queued", "running")


@dataclass
class Job:
    id: str
    created_at: str
    name: str
    ref_name: str
    scan_name: str
    ref_file: str
    scan_file: str
    settings: dict = field(default_factory=dict)
    status: str = "queued"
    region_count: int | None = None
    seconds: float | None = None
    peak_mb: float | None = None
    error: str | None = None
    finished_at: str | None = None

    @property
    def active(self) -> bool:
        return self.status in ACTIVE

    @property
    def display_mode(self) -> str:
        """What the CLI will actually do: two PDFs (and not photo) = digital comparison."""
        if self.settings.get("mode") == "photo":
            return "photo"
        both_pdf = all(n.lower().endswith(".pdf") for n in (self.ref_name, self.scan_name))
        if both_pdf:
            return "PDF vs PDF"
        return "scanner, full sheet" if self.settings.get("sheet") else "scanner"


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class Store:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.jobs_dir = data_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = data_dir / "printinspect.db"
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    @staticmethod
    def _row(r: sqlite3.Row) -> Job:
        d = dict(r)
        d["settings"] = json.loads(d["settings"])
        return Job(**d)

    def expected_path(self, job: "Job") -> Path:
        """Expected areas belong to the design file itself, so re-uploads of it share them."""
        return self.data_dir / "expected" / f"{_file_hash(self.job_dir(job.id) / job.ref_file)}.json"

    def expected(self, job: "Job") -> list[dict]:
        p = self.expected_path(job)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

    def save_expected(self, job: "Job", areas: list[dict]) -> None:
        p = self.expected_path(job)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(areas, indent=1), encoding="utf-8")

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def new_id(self) -> str:
        return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"

    def create(self, job: Job) -> Job:
        with self._conn() as c:
            c.execute(
                "INSERT INTO jobs (id, created_at, name, ref_name, scan_name, ref_file, scan_file, settings, status)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job.id, job.created_at, job.name, job.ref_name, job.scan_name, job.ref_file, job.scan_file,
                 json.dumps(job.settings), job.status),
            )
        return job

    def get(self, job_id: str) -> Job | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row(r) if r else None

    def list(self, limit: int = 200) -> list[Job]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM jobs ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r) for r in rows]

    def ids_with_status(self, *statuses: str) -> list[str]:
        q = f"SELECT id FROM jobs WHERE status IN ({','.join('?' * len(statuses))}) ORDER BY created_at, id"
        with self._conn() as c:
            return [r["id"] for r in c.execute(q, statuses).fetchall()]

    def update(self, job_id: str, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._conn() as c:
            c.execute(f"UPDATE jobs SET {cols} WHERE id = ?", (*fields.values(), job_id))

    def delete(self, job_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
