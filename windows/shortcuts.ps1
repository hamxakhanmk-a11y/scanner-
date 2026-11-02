# Creates or refreshes the desktop shortcuts, with their red icons.
# Run by setup.ps1 and by the Update shortcut. Safe to re-run.
$root = Split-Path -Parent $PSScriptRoot
$desktop = [Environment]::GetFolderPath("Desktop")
$ws = New-Object -ComObject WScript.Shell

$lnk = $ws.CreateShortcut((Join-Path $desktop "Print Inspection (Text Check).lnk"))
$lnk.TargetPath = Join-Path $root "start_app.bat"
$lnk.WorkingDirectory = $root
$lnk.IconLocation = (Join-Path $root "windows\print_inspection.ico") + ",0"
$lnk.Description = "Start Print Inspection with the text check (opens in your browser)"
$lnk.Save()

$lnk = $ws.CreateShortcut((Join-Path $desktop "Update Print Inspection.lnk"))
$lnk.TargetPath = Join-Path $root "update_app.bat"
$lnk.WorkingDirectory = $root
$lnk.IconLocation = (Join-Path $root "windows\update.ico") + ",0"
$lnk.Description = "Download the latest version of Print Inspection from GitHub"
$lnk.Save()

# Ask Windows to show the new icons straight away.
& ie4uinit.exe -show 2>$null
Write-Host "  'Print Inspection (Text Check)' and 'Update Print Inspection' shortcuts are on the desktop"
