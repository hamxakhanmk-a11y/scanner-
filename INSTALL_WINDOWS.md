# Installing Print Inspection on the scanner PC (Windows 10/11)

Everything runs on this one PC: the Contex scanner saves scans into a shared folder on it,
and the app runs here and opens in the browser at `http://localhost:8001`.

```
 Contex SD One MF (192.168.0.35) ──LAN──► this PC: C:\ScannerInbox  ──►  Print Inspection app
```

## 0. Before you start

- **Give the PC a fixed address** in the router/gateway (a DHCP reservation, the same way the
  scanner got `192.168.0.35`). The scanner stores this PC's address, so it must not change.
- **Scanner network settings**: the scanner still has the `192.168.2.2` address from testing on
  the Mac. On its touchscreen, switch it to DHCP (so it picks up its `.35` reservation), or set
  it manually to IP `192.168.0.35`, mask `255.255.255.0`, gateway = your router (e.g. `192.168.0.1`).
- Needs internet once, for downloading Python and packages (~400 MB).

## 1. Copy the app

1. Install [Git for Windows](https://git-scm.com/download/win) if the PC doesn't have it.
2. Open a terminal and download the app (sign in to GitHub if a browser window asks):

   ```powershell
   git clone https://github.com/hamxakhanmk-a11y/scanner-.git C:\PrintInspection\print-inspection-text
   ```

   Avoid Desktop/Documents if they sync to OneDrive.

## 2. Install (normal user)

In File Explorer open `C:\PrintInspection\print-inspection-text`, right-click an empty area →
**Open in Terminal**, and run:

```powershell
powershell -ExecutionPolicy Bypass -File windows\setup.ps1
```

It installs Python 3.11 and the exact package versions into `.venv`, checks RAM/disk, runs a
self-test inspection, and puts a **Print Inspection (Text Check)** shortcut on the desktop. Takes a few
minutes the first time. Safe to re-run.

## 3. Scanner shared folder (Administrator, once)

Start menu → type **Terminal** → right-click → **Run as administrator**, then:

```powershell
cd C:\PrintInspection\print-inspection-text
powershell -ExecutionPolicy Bypass -File windows\setup_scanner_share.ps1
```

It asks you to choose a password for the `scanner` account (**letters and digits only** — you
type it on the touchscreen), then creates:

- a hidden local account `scanner` (can't sign in to Windows; only for the share)
- `C:\ScannerInbox`, shared as `ScannerInbox` (scanner can write; you can open/delete scans)
- firewall: File and Printer Sharing allowed on **Private** networks (it offers to switch the
  LAN from Public to Private if needed)

At the end it prints the values for the scanner.

## 4. Point the scanner at the PC

Scanner touchscreen → **Network Drive**:

| Field | Value |
|---|---|
| Server | this PC's IP (printed by the script, e.g. `192.168.0.x`) |
| Share name | `ScannerInbox` |
| Username | `scanner` |
| Password | the one you chose |

Press **Test**. Then scan a sheet (colour, 600 dpi, TIFF, auto-enhance off) — the file should
appear in `C:\ScannerInbox`. On the 100 Mbit link a full 36×25" TIFF takes about 15 seconds at
300 dpi (~150 MB) and roughly four times that at 600 dpi; wait for the scanner to finish
before using it.

## 5. Use it

Double-click **Print Inspection (Text Check)** on the desktop (a console window opens — leave it open;
closing it stops the app). In the browser: upload the approved PDF and the scan from
`C:\ScannerInbox`, choose **Scanner**, run. Jobs are stored in `C:\Users\<you>\PrintInspectionText`.

## Troubleshooting

| Problem | Try |
|---|---|
| Test says **credentials error** | Username `PCNAME\scanner` (the script prints the PC name). Re-run step 3 to reset the password. |
| Test says **cannot connect / server not found** | From the PC: `ping 192.168.0.35`. Check the network is **Private** (Settings → Network → Properties). Check Server is the PC's current IP. |
| Connects but fails on Windows 11 24H2 | Newer Windows can require SMB signing that some scanners don't support. Admin Terminal: `Get-SmbServerConfiguration \| Select RequireSecuritySignature`. If `True`, `Set-SmbServerConfiguration -RequireSecuritySignature $false` (only on this trusted LAN). |
| Scans appear but you can't open them | Re-run step 3 (re-applies folder permissions). |
| `setup.ps1` blocked by policy | Use the exact `powershell -ExecutionPolicy Bypass -File ...` command shown. |
| App window shows an error | Copy the text from the console window and the job's run log (on the job page). |

## Updating later

Double-click **Update Print Inspection** on the desktop, then restart the app if it is open.
It downloads the latest version from GitHub and installs any new packages. Job data is stored
separately in your user folder and is kept.
