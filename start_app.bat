@echo off
rem Windows: double-click to start Print Inspection (text check version, opens in your browser).
rem Runs on port 8001 with its own data folder, so it can run next to the original app (port 8000).
cd /d "%~dp0"
set PYTHONUTF8=1
.venv\Scripts\python.exe -m printinspect.web --port 8001 --data "%USERPROFILE%\PrintInspectionText" %*
pause
