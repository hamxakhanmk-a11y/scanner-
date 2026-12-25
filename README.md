# Print Inspection — Milestone 1

CLI that compares one scanned up against its client-approved PDF, aligns them,
and writes a diff heatmap, a list of flagged regions, and per-stage memory/timing.
See `CLAUDE.md` for the project brief.

## Setup (macOS / Linux / Windows)

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.txt
```

## App (browser UI)

Double-click `start_app.command` (Mac) or `start_app.bat` (Windows), or:

```sh
.venv/bin/python -m printinspect.web            # opens http://localhost:8000
```

Upload the approved design (PDF or image) and the scan/photo, pick **Scanner** or **Phone photo**,
and run. The second file can also be a **PDF**: two PDFs are compared digitally (exact colours,
ΔE threshold 4, tolerance 1 px, no tone matching), e.g. our designed sheet vs the client's file. Jobs run one at a time in the background (each in its own process, so memory is freed
after every job). The job page shows pass/fail, the heatmap, and a reference-vs-scan crop of each
flagged region; "Run again" re-runs the same files with other settings.

- Listens on `127.0.0.1` only (this PC). `--port`, `--no-browser`, `--data DIR` are available.
- Jobs are stored in `~/PrintInspection` (override with `--data` or `PRINTINSPECT_DATA`):
  `printinspect.db` (SQLite) + `jobs/<id>/` (inputs and outputs). Back up by copying the folder.

## CLI

```sh
.venv/bin/python -m printinspect REFERENCE.pdf SCAN.tif -o runs/job123
```

Options: `--page`, `--dpi` (default 300, match the scan), `--threshold` (ΔE, default 12),
`--min-area` (px, default 40), `--group` (merge blobs within px, default 12), `--tolerance` (misregistration px, default 2), `--blur`
(sigma px, default 1.5), `--border`, `--ignore-mask mask.png` (white = ignore; foil/UV/varnish,
in reference pixel frame), `--no-ecc`, `--save-aligned`, `-v`.

Exit code: `0` pass, `1` regions flagged, `2` error (e.g. alignment failed).

Outputs in the run directory:

| file | contents |
|---|---|
| `heatmap.png` | reference (washed out) + ΔE heat overlay, flagged regions boxed & numbered |
| `flag_mask.png` | binary mask of flagged pixels |
| `result.json` | status, regions (px + mm, max/mean ΔE), homography, params, metrics |
| `run.log` | log incl. per-stage time, RSS start/end and peak |

## Pipeline (milestone 1)

1. Rasterize PDF page at `--dpi` (PyMuPDF, device RGB — no ICC yet).
2. Load scan (OpenCV; up to 2³¹ px).
3. Align: SIFT + MAGSAC homography on ≤2000 px downscale → ECC homography refinement at ≤3000 px → one full-res warp.
4. Diff: Gaussian blur → per-channel histogram match scan→reference → Lab →
   symmetric *tolerance-band* ΔE (each image vs. the other's ±r px min/max envelope, so edge
   misregistration ≤ r px doesn't fire) → threshold → open/close → connected components ≥ min area.

## Text check (v0.2)

When the design is a PDF **with live text** (CorelDRAW: export text as text, not curves),
every word is checked character by character against the print (`printinspect/text.py`):
the word is re-registered locally (template match + bounded ECC affine), the expected print
is predicted from a 4x-supersampled render of the PDF (fitted blur + tone curve), and missing /
extra ink is summed over a small radius. Each flag names the word and the characters, e.g.
`"120": character "2" printed differently`. Words the scan doesn't cover are listed as
unchecked; a PDF without a text layer is reported, never silently passed.

Options: `--text-mass` (default 0.4; lower = more sensitive), `--text-tol`, `--text-excess`,
`--no-text`.

### Full sheets

Every scan is searched for copies of the one-carton design, facing any way. With more than one, each
up is turned upright and checked, and a sheet overview is drawn. There is nothing to choose; `--ups N`
fails the sheet when a different number of ups is found, `--sheet` / `--single` force the layout.

- The design's real size on the scan is measured first (matching features vote for scale, direction and
  position), so a wrong DPI setting is corrected instead of matching one bogus up facing the wrong way.
- Works for PDF and image designs, scans, phone photos and imposed PDFs. On a sheet, whatever lies
  outside the carton's outline belongs to its neighbours and is not compared.
- An up is only accepted where the sheet search placed it, so its neighbour can't be compared instead.
  Cartons with too little detail for feature matching are lined up from their place on the sheet.
- Printed areas as large as an up that don't match the design are reported as not checked.
- Phone photos of a whole sheet are too coarse for small text: every up is found, but expect false flags.

### Planted-defect benchmark

```sh
.venv/Scripts/python scripts/bench_text.py --dpi 600 --out bench_text/d600
```

Plants text errors (changed digit/letter, missing decimal point, missing character, voids,
scratches, ink spots) into English, Russian and Urdu lines at 5–10 pt, "scans" them, and
reports the detection rate per defect type and font size. Results on the synthetic scans
(not yet validated on real scans):

| | 300 DPI | 600 DPI |
|---|---|---|
| Changed digit / letter, missing decimal point, missing character (5–10 pt) | 100% | 100% |
| Void / scratch / spot ≥ 0.2 mm | 100% | 100% |
| 0.12 mm: void / spot / scratch | 0% / 77% / 100% | 100% / 100% / 100% |
| 0.08 mm: void / spot / scratch | 0% / 80% / 83% | 0% / 90% / 93% |
| False alarms on a clean sheet | 2 | 0 |
| Original app (scanner defaults, before v0.2) | 5% overall | – |

### Real sheets (v0.3)

Tuned on a real job: 15 ups at 300 DPI, Contex SD One MF, design exported with text as outlines.

- The carton is isolated from the page's tables and white space; the dieline is ignored.
- Text and graphics are split into blocks from the design image, so outlined text is checked in
  any language (characters can only be named for live text).
- Each block is searched for individually, because printed elements can sit 1-4 mm from the
  design. Those are reported as moved and don't fail the sheet.
- **Ups against their median** finds one-up faults. **The design against the median** finds what
  is wrong on every up, reported once. **Local contrast where the design is empty** finds extra
  printing.

- A difference is dropped if it vanishes when its small surroundings are lined up again: no shift
  can make missing or extra ink go away.
- Each block is compared in the colour channel where its content shows, outside any pictures.
- A design file laid out unlike the plates (an approval drawing with a blank line added, or a
  section placed differently) is followed: big blocks are searched for up to 12 mm away, small ones
  go where the big blocks around them went. Such blocks are listed as moved and still compared.
  Panels printed in a different order (Artinil-K) can sit further away than that and are not
  followed: the job page then says the design doesn't match the sheet's layout.
- The scan's own DPI (stored in the TIFF) is used when the form says otherwise.
- Pictures placed in the PDF (photos, logos, gradients) only count larger differences, because they
  never print exactly like their file. The job page says so when a design has them.

`scripts/bench_real.py DESIGN.pdf SHEET.tif --ups N` plants defects into a copy of a real scan.
Result on that job at 300 DPI, default settings:

| Planted in the real scan | Caught |
|---|---|
| On all ups: erased character / erased small dot | 13/13, 9/10 (the miss is inside a logo) |
| On one up: erased character / erased small dot | 5/6 (the miss is a gradient line), 4/4 |
| On one up: ink spot 0.3 mm / 0.2 mm | 7/7, 5/7 |
| On one up: void 0.2 mm inside a stroke | 2/7 |
| In pictures: patches of 10-40 px on all ups; 6-12 px of ink on one up | 4/4; 2/2 on diamonds |
| In a logo, on one up: 4 px and 8 px of ink | 0/2 |

Characters were erased, not replaced, and one job isn't a validation. Client artwork stays out
of the repo (`bench_text/` is ignored).

## Testing

```sh
.venv/bin/python scripts/make_sample.py --out samples   # synthetic ref + clean/defective scans
.venv/bin/python -m pytest -q
.venv/bin/python scripts/bench_large.py --out bench     # full 36x25in sheet @300 DPI
```

Benchmark on M3 (full 81 MP sheet in one pass, i.e. worse than the per-up target design):
**peak RSS 6.4 GB, 11 s**. 4 regions, all in the one defective up; none elsewhere.

## Known limitations / next steps

- Global colour shifts on large flat areas are absorbed by histogram matching — by design;
  colour drift is milestone-later work (ΔE2000 vs. golden OK-sheet scan, step 8).
- No ICC conversion yet; needs the press profile (open question).
- Single global homography; local paper stretch (optical flow / mesh) not yet handled.
- Not yet: pyvips tiled loading, OCR, barcode verify, hot folder, operator review, Windows service.
