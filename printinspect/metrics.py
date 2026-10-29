"""Per-stage timing and peak-memory tracking (cross-platform via psutil)."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import psutil

log = logging.getLogger(__name__)

MB = 1024 * 1024


class _RssSampler(threading.Thread):
    """Background thread that samples process RSS to catch transient peaks."""

    def __init__(self, interval_s: float = 0.02) -> None:
        super().__init__(daemon=True)
        self._proc = psutil.Process()
        self._interval = interval_s
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self.peak = self._proc.memory_info().rss

    def run(self) -> None:
        while not self._stop_evt.is_set():
            self.sample()
            time.sleep(self._interval)

    def sample(self) -> int:
        rss = self._proc.memory_info().rss
        with self._lock:
            if rss > self.peak:
                self.peak = rss
        return rss

    def reset_peak(self) -> None:
        with self._lock:
            self.peak = self._proc.memory_info().rss

    def stop(self) -> None:
        self._stop_evt.set()


@dataclass
class StageRecord:
    name: str
    seconds: float
    rss_start_mb: float
    rss_end_mb: float
    peak_rss_mb: float


@dataclass
class RunMetrics:
    stages: list[StageRecord] = field(default_factory=list)
    _sampler: _RssSampler | None = None
    _t0: float = 0.0
    overall_peak_mb: float = 0.0

    def start(self) -> None:
        self._sampler = _RssSampler()
        self._sampler.start()
        self._t0 = time.perf_counter()

    def stop(self) -> None:
        if self._sampler:
            self._sampler.sample()
            self.overall_peak_mb = max(self.overall_peak_mb, self._sampler.peak / MB)
            self._sampler.stop()
            self._sampler.join(timeout=1)

    @contextmanager
    def stage(self, name: str):
        assert self._sampler is not None, "call start() first"
        s = self._sampler
        # Overall peak must be captured before the per-stage reset.
        self.overall_peak_mb = max(self.overall_peak_mb, s.peak / MB)
        rss0 = s.sample()
        s.reset_peak()
        t = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t
            rss1 = s.sample()
            peak = s.peak
            self.overall_peak_mb = max(self.overall_peak_mb, peak / MB)
            rec = StageRecord(name, dt, rss0 / MB, rss1 / MB, peak / MB)
            self.stages.append(rec)
            log.info(
                "stage %-14s %7.2fs  rss %7.1f -> %7.1f MB  peak %7.1f MB",
                name, dt, rec.rss_start_mb, rec.rss_end_mb, rec.peak_rss_mb,
            )

    @property
    def total_seconds(self) -> float:
        return time.perf_counter() - self._t0

    def to_dict(self) -> dict:
        return {
            "total_seconds": round(sum(s.seconds for s in self.stages), 3),
            "peak_rss_mb": round(self.overall_peak_mb, 1),
            "stages": [
                {
                    "name": s.name,
                    "seconds": round(s.seconds, 3),
                    "rss_start_mb": round(s.rss_start_mb, 1),
                    "rss_end_mb": round(s.rss_end_mb, 1),
                    "peak_rss_mb": round(s.peak_rss_mb, 1),
                }
                for s in self.stages
            ],
        }
