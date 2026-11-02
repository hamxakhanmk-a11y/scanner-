@echo off
rem Windows: double-click to download the latest version from GitHub and install new packages.
rem Job history and scans are stored outside this folder and are not touched.
title Update Print Inspection
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

echo.
echo   Downloading the latest version from GitHub...
echo.
git pull --ff-only
if errorlevel 1 goto pull_failed

if not exist ".venv\Scripts\python.exe" goto no_venv

echo.
echo   Installing any new packages...
echo.
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 goto packages_failed

powershell -NoProfile -ExecutionPolicy Bypass -File windows\shortcuts.ps1

echo.
echo   Update finished. If the app is open, close its window and start it again.
goto done

:pull_failed
echo.
echo   UPDATE FAILED: nothing was changed. Check the internet connection and GitHub sign-in.
echo   If this PC has its own unsaved code changes, upload or undo those first.
goto done

:no_venv
echo.
echo   The code is updated, but the app is not installed on this PC yet. Run:
echo   powershell -ExecutionPolicy Bypass -File windows\setup.ps1
goto done

:packages_failed
echo.
echo   The code is updated, but installing packages failed. Check the internet connection,
echo   then run this update again. The app may not start until this succeeds.
goto done

:done
echo.
pause
