# Print Inspection - Windows setup.
# Run once from the project folder as your normal (non-admin) user:
#   powershell -ExecutionPolicy Bypass -File windows\setup.ps1
# Installs uv + Python 3.11, creates .venv with the pinned packages, checks the PC,
# and puts a "Print Inspection" shortcut on the desktop. Safe to re-run.

# Native tools (uv, python) log to stderr; in Windows PowerShell 5.1 "Stop" would turn that
# into terminating errors, so we keep "Continue" and check exit codes explicitly instead.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Step($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }
function Check-Exit($what) {
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}

Step "Checking this PC"
$cs = Get-CimInstance Win32_ComputerSystem -ErrorAction Stop
$ramGB = [math]::Round($cs.TotalPhysicalMemory / 1GB, 1)
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
$freeGB = [math]::Round((Get-PSDrive -Name ($root.Substring(0, 1))).Free / 1GB, 1)
Write-Host "  CPU:  $cpu"
Write-Host "  RAM:  $ramGB GB"
Write-Host "  Free disk on $($root.Substring(0, 2)): $freeGB GB"
if ($ramGB -lt 11) {
    Write-Warning "Less than 12 GB RAM: full 36x25in sheets peak around 5 GB; close other programs while inspecting."
}
if ($freeGB -lt 20) {
    Write-Warning "Less than 20 GB free: full-sheet scans are 150+ MB each and job history adds up."
}

Step "Installing uv (Python installer), if needed"
$uvDir = Join-Path $env:USERPROFILE ".local\bin"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    if (Test-Path (Join-Path $uvDir "uv.exe")) {
        $env:Path = "$uvDir;$env:Path"
    } else {
        powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        Check-Exit "uv install"
        $env:Path = "$uvDir;$env:Path"
    }
}
uv --version
Check-Exit "uv"

Step "Installing Python 3.11"
uv python install 3.11
Check-Exit "Python install"

Step "Creating .venv and installing packages (first time takes a few minutes)"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    uv venv --python 3.11 .venv
    Check-Exit "venv creation"
}
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
Check-Exit "package install"

Step "Self-test"
.venv\Scripts\python.exe -c "import cv2, pymupdf, fastapi, uvicorn, pillow_heif, psutil; import printinspect.web.app; print('  imports OK')"
Check-Exit "import self-test"
$env:PYTHONUTF8 = "1"
$tmp = Join-Path $env:TEMP "printinspect-selftest"
.venv\Scripts\python.exe scripts\make_sample.py --out "$tmp\samples" | Out-Null
Check-Exit "sample generation"
.venv\Scripts\python.exe -m printinspect "$tmp\samples\reference.pdf" "$tmp\samples\scan_defects.tif" -o "$tmp\run"
if ($LASTEXITCODE -ne 1) { throw "self-test inspection did not flag the planted defects (exit $LASTEXITCODE)" }
Write-Host "  inspection self-test OK (planted defects found)"
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue

Step "Desktop shortcut"
$desktop = [Environment]::GetFolderPath("Desktop")
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut((Join-Path $desktop "Print Inspection (Text Check).lnk"))
$lnk.TargetPath = Join-Path $root "start_app.bat"
$lnk.WorkingDirectory = $root
$lnk.Description = "Start Print Inspection with the text check (opens in your browser)"
$lnk.Save()
$lnk = $ws.CreateShortcut((Join-Path $desktop "Update Print Inspection.lnk"))
$lnk.TargetPath = Join-Path $root "update_app.bat"
$lnk.WorkingDirectory = $root
$lnk.Description = "Download the latest version of Print Inspection from GitHub"
$lnk.Save()
Write-Host "  'Print Inspection (Text Check)' and 'Update Print Inspection' shortcuts created on the desktop"

Write-Host "`nSetup complete. Next: run windows\setup_scanner_share.ps1 as Administrator (see INSTALL_WINDOWS.md)." -ForegroundColor Green
