#!/bin/bash
# macOS: double-click to start Print Inspection (opens in your browser).
cd "$(dirname "$0")"
exec .venv/bin/python -m printinspect.web "$@"
