"""Bundle the app into a zip to copy to another PC (e.g. the Windows PC by the scanner).

Includes code, Windows/Mac launchers, setup scripts and pinned requirements; leaves out
this machine's .venv, job data, test images and run outputs.

Usage: python scripts/make_release.py   ->  dist/print-inspection-<version>-<date>.zip
"""

from __future__ import annotations

import sys
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from printinspect import __version__  # noqa: E402

INCLUDE = [
    "printinspect", "scripts", "tests", "windows",
    "requirements.txt", ".python-version", "README.md", "INSTALL_WINDOWS.md", "CLAUDE.md",
    "start_app.bat", "start_app.command",
]
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc"}


def main() -> None:
    out = ROOT / "dist" / f"print-inspection-{__version__}-{date.today():%Y%m%d}.zip"
    out.parent.mkdir(exist_ok=True)
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            src = ROOT / item
            if not src.exists():
                print(f"  (skipping missing {item})")
                continue
            files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())
            for f in files:
                rel = f.relative_to(ROOT)
                if SKIP_PARTS & set(rel.parts) or f.suffix in SKIP_SUFFIXES:
                    continue
                z.write(f, Path("print-inspection") / rel)
                count += 1
    print(f"wrote {out} ({count} files, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
