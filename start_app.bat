@echo off
rem Windows: double-click to start Print Inspection (opens in your browser).
cd /d "%~dp0"
set PYTHONUTF8=1
.venv\Scripts\python.exe -m printinspect.web %*
pause
