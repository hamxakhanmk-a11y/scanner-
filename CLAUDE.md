# Print Inspection — Project Brief

QC tool for Supreme Art (packaging printing). Scan printed sheets, compare against the client-approved design file, flag misspellings / content errors and color drift that manual QC misses.

## Core decisions (already made — don't re-litigate)
- **Classical computer vision, not an LLM**, for detection. LLM optional later only for describing flagged regions.
- **Python** for all processing. Prototype on macOS (M3, 24 GB), production on a Windows 10 or Linux PC (7th gen i5, RAM to be upgraded to 16 GB). Code must be cross-platform.
- **Architecture:** local FastAPI service + hot-folder watcher + browser UI served by the same service on the LAN. No Electron. No Vercel/serverless for processing (images too large). Later: pull approved PDF from / post results to the Supreme Art ERP (Supabase).

## Inputs
- Reference: client-approved PDF, rasterized at scan DPI.
- Scan: largest sheets **36 × 25 in**, scanned at **300 DPI** (~10,800 × 7,500 px, ~81 MP). Scanner model TBD (wide-format feed; board thickness and color repeatability unconfirmed).
- Sheets contain multiple **ups** (cartons) per imposition.

## Pipeline
1. Rasterize reference PDF at 300 DPI → convert to Lab via press ICC profile (Pillow ImageCms / LittleCMS; keep ICC files in repo).
2. Load scan without loading full sheet as floats — use **pyvips** or tiled reads.
3. Split sheet into ups (imposition layout or template matching). **Process one up at a time.**
4. Align each up to reference: ORB/SIFT + RANSAC homography (coarse) → ECC or optical flow (fine, handles paper stretch).
5. Content check: slight blur (suppress halftone dots) → SSIM / abs-diff map → threshold → morphology → flag blobs above min area. Pixel diff is the **primary** detector.
6. OCR (PaddleOCR or Tesseract) only on defined text regions, diff text vs reference. Secondary check; unreliable on 4–6 pt text at 300 DPI.
7. Barcode/QR decode + verify.
8. Color: Delta E 2000 on solid/flat regions. Compare against a scan of the **approved OK sheet** (golden sample) for drift; PDF is for content only. Threshold ~ΔE > 3 (tunable).
9. Output: heatmap overlay + pass/fail per up, saved per job.
- Mask foil / metallic / UV spot / heavy varnish regions (scanner false positives).

## Engineering constraints
- `pathlib` everywhere; no hardcoded paths.
- Pin Python minor version (3.11) and exact deps in `requirements.txt`.
- Hot folder: wait until file size is stable before processing (scanner writes slowly).
- `float32`, never float64; free intermediates.
- **Log peak memory and per-stage timing on every run.** Target: full 36×25" sheet peaks under 8 GB.
- Optional: Docker `--memory=12g` to simulate the production PC.
- Windows production: run as a service via NSSM or Task Scheduler.

## Suggested stack
opencv-python, scikit-image, pyvips, numpy, colour-science, Pillow, PyMuPDF (PDF rasterize), paddleocr or pytesseract, pyzbar/zxing-cpp, fastapi, uvicorn, watchdog, psutil.

## First milestone
CLI that takes one reference PDF + one scan (single up), aligns, produces a diff heatmap PNG + list of flagged regions, and logs memory/timing. No UI, no hot folder yet.

## Open questions
- Scanner model, max media thickness, color calibration capability.
- Source of imposition layout (from prepress file or detect).
- Press ICC profile available?
