"""Start the Print Inspection app: python -m printinspect.web [--port 8000] [--data DIR]"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .app import create_app


def default_data_dir() -> Path:
    env = os.environ.get("PRINTINSPECT_DATA")
    return Path(env) if env else Path.home() / "PrintInspection"


def main() -> None:
    p = argparse.ArgumentParser(prog="printinspect.web", description=__doc__)
    p.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this PC only (default)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--data", type=Path, default=default_data_dir(), help="where jobs are stored")
    p.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    a = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    a.data.mkdir(parents=True, exist_ok=True)
    url = f"http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}"
    print(f"\n  Print Inspection running at {url}\n  Data folder: {a.data}\n  Press Ctrl+C to stop.\n")
    if not a.no_browser:
        threading.Timer(1.2, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(a.data), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
