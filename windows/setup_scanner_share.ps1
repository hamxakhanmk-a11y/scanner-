# Print Inspection - shared folder the Contex scanner saves into.
# Run once in an *Administrator* PowerShell from the project folder:
#   powershell -ExecutionPolicy Bypass -File windows\setup_scanner_share.ps1
#
# Creates:
#   - local account "scanner" (hidden from the sign-in screen, password never expires)
#   - folder C:\ScannerInbox, shared as \\<this PC>\ScannerInbox
#     (scanner account: change; local Users: modify, so you can open and tidy scans)
#   - enables File and Printer Sharing in the firewall for Private networks
# Safe to re-run (re-running lets you set a new scanner password).

#Requires -RunAsAdministrator
param(
    [string]$InboxPath = "C:\ScannerInbox",
    [string]$ShareName = "ScannerInbox",
    [string]$ScannerUser = "scanner"
)
$ErrorActionPreference = "Stop"
function Step($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }

Step "Scanner account '$ScannerUser'"
Write-Host "  Pick a password of letters and digits only (you'll type it on the scanner's touchscreen)."
$pw = Read-Host "  Password for '$ScannerUser'" -AsSecureString
$pw2 = Read-Host "  Repeat password" -AsSecureString
$plain1 = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($pw))
$plain2 = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($pw2))
if ($plain1 -ne $plain2) { throw "Passwords don't match - run the script again." }
if ($plain1.Length -lt 6) { throw "Use at least 6 characters." }
$plain1 = $null; $plain2 = $null

if (Get-LocalUser -Name $ScannerUser -ErrorAction SilentlyContinue) {
    Set-LocalUser -Name $ScannerUser -Password $pw -PasswordNeverExpires $true
    Write-Host "  existing account updated"
} else {
    New-LocalUser -Name $ScannerUser -Password $pw -FullName "Scanner (file drop)" `
        -Description "Used by the Contex scanner to save scans into $InboxPath" `
        -PasswordNeverExpires -UserMayNotChangePassword | Out-Null
    Write-Host "  account created"
}
# Hide it from the Windows sign-in screen (it only exists for file sharing).
$hideKey = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon\SpecialAccounts\UserList"
New-Item -Path $hideKey -Force | Out-Null
New-ItemProperty -Path $hideKey -Name $ScannerUser -Value 0 -PropertyType DWord -Force | Out-Null

Step "Folder $InboxPath"
New-Item -ItemType Directory -Force -Path $InboxPath | Out-Null
# Scanner may create/overwrite files; every local user (S-1-5-32-545 = Users) may open and tidy them.
icacls $InboxPath /grant "${ScannerUser}:(OI)(CI)M" "*S-1-5-32-545:(OI)(CI)M" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "setting folder permissions failed" }
Write-Host "  permissions set"

Step "Share \\$env:COMPUTERNAME\$ShareName"
Set-Service -Name LanmanServer -StartupType Automatic
Start-Service -Name LanmanServer
if (Get-SmbShare -Name $ShareName -ErrorAction SilentlyContinue) {
    Remove-SmbShare -Name $ShareName -Force
}
# Administrators group by SID (its name is translated on non-English Windows).
$admins = (New-Object System.Security.Principal.SecurityIdentifier("S-1-5-32-544")).Translate(
    [System.Security.Principal.NTAccount]).Value
New-SmbShare -Name $ShareName -Path $InboxPath -ChangeAccess $ScannerUser -FullAccess $admins `
    -Description "Contex scanner drop folder" | Out-Null
Write-Host "  shared"

Step "Network profile and firewall"
$profiles = Get-NetConnectionProfile
foreach ($p in $profiles) {
    Write-Host ("  {0}: {1}" -f $p.InterfaceAlias, $p.NetworkCategory)
}
$public = $profiles | Where-Object { $_.NetworkCategory -eq "Public" }
if ($public) {
    Write-Host "  File sharing is blocked on 'Public' networks. Your office LAN should be 'Private'."
    $ans = Read-Host "  Set the network(s) above marked Public to Private? (y/n)"
    if ($ans -match "^[yY]") {
        $public | Set-NetConnectionProfile -NetworkCategory Private
        Write-Host "  set to Private"
    } else {
        Write-Warning "Left as Public - the scanner won't be able to reach the share until the network is Private."
    }
}
# "File and Printer Sharing" rule group, referenced by resource ID so it works in any Windows language.
Get-NetFirewallRule -Group "@FirewallAPI.dll,-28502" |
    Where-Object { $_.Profile -match "Private" -or $_.Profile -eq "Any" } |
    Enable-NetFirewallRule
Write-Host "  File and Printer Sharing allowed on Private networks"

Step "Done - enter these on the scanner (Network Drive)"
$ips = Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
    Select-Object -ExpandProperty IPAddress
Write-Host ("  Server     : {0}" -f ($ips -join "  or  "))
Write-Host  "  Share name : $ShareName"
Write-Host  "  Username   : $ScannerUser      (if Test fails, try $env:COMPUTERNAME\$ScannerUser)"
Write-Host  "  Password   : the one you just chose"
Write-Host "`n  Reserve this PC's IP in the router (DHCP reservation) so the address never changes." -ForegroundColor Yellow
