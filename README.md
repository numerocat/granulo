# Granulo

Granulo measures the size distribution of blasted rock from photos. Photograph the rock with a scale object in view
(by default two 0.25 m balls); Granulo outlines every fragment, measures it under the photo's perspective, and gives
**P80, P50, mean size and fines %**, with the grading curve behind them. Several photos of the same rock are merged
into one curve.

It runs on one computer, in the browser, with no cloud service: photos and results stay on the machine.

- Works with handheld photos taken at an angle. With two or more scale references (balls found automatically, a
  known length or ArUco markers), near and far rock are each measured at their own scale.
- Runs on a normal CPU, no GPU needed. Fragments are found by classical gap detection plus SAM 2.1, and the outlines
  can be corrected by hand.
- Fits Swebrec, Rosin-Rammler, Kuz-Ram, Gates-Gaudin-Schuhmann and the two-component model (TCM) to the curve, and
  uses the best fit unless you pick one.
- Every step can be skipped: scale, area and detection all have defaults.
- Exports to Excel, CSV and JSON, plus a printable report.
- Includes a kit to fine-tune the detection model on your own photos (`training/`).

## Try it online

A preview runs at **[granulo.tailf102f4.ts.net](https://granulo.tailf102f4.ts.net)**, on computers and phones, with a
sample project ready to open. It is meant for a first look: it runs a lighter setup on a single PC and may be offline
at times, so for real measurements install Granulo on your own computer (below).

| | Online preview | On your computer |
|---|---|---|
| Detection | SAM 2.1 + classical, photos reduced to 1600 px | SAM 2.1 + classical at 2048 px, or Cellpose-SAM |
| Speed | One photo at a time for all visitors | As fast as your computer |
| Photos | Up to 12 per visitor; a copy is kept by the author ([privacy](https://granulo.tailf102f4.ts.net/privacy)) | Stay on your computer |
| Your work | Deleted after a few days | Kept in `data/` |

## Requirements

- Windows, macOS or Linux, with 8 GB of RAM or more. No GPU is needed.
- About 3 GB of free disk, for Python, the packages and the detection model.

## How to run it

**1. Install uv** (once). [uv](https://docs.astral.sh/uv/) installs the right Python and the packages Granulo needs,
without touching any Python you already have. Paste one line in a terminal:

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# macOS or Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. Download Granulo**: *Code > Download ZIP* on this page, and unzip it (or `git clone` it).

**3. Start it**: double-click `start.bat` in the Granulo folder (Windows), or run `./start.sh` (macOS, Linux). The
app opens in your browser at http://127.0.0.1:8000. The first start takes a few minutes, while Python and the
packages install; later starts take seconds. To stop it, close the window (or press Ctrl+C).

**4. Use it**:

1. *New project*: give it a name.
2. Add your photos, with *Detect the fragments right after upload* ticked. Each photo takes a few minutes on a CPU;
   the first one also downloads the detection model (about 180 MB).
3. Open the *Results* tab: P80, P50, mean size and fines %.

Each photo can also be opened to check or change its steps: scale, area, detection, review. Photos and results stay
on your computer, in the `data/` folder.

### With pip instead of uv

If you prefer pip, you need **Python 3.12** (3.13 is not supported yet; check with `python --version`). In the
Granulo folder:

```bash
python -m venv .venv                 # a separate environment for Granulo's packages (recommended)
.venv\Scripts\activate               # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt      # about 5 minutes the first time
granulo serve --open
```

Next time, only the `activate` line and `granulo serve --open` are needed. Without uv, the commands below are typed
without `uv run` in front (for example `granulo analyze photo.jpg --out results`).

### Without the browser

One command analyses one photo and writes the results to a folder:

```bash
uv run granulo analyze hand2.png --out results
```

It prints P80, P50, the mean size and the fines, and `results` then holds `overlay.jpg` (the fragments found),
`grading-curve.svg`, `curve.csv`, `fragments.csv` and `results.json`. Add `--engine classical` for a check in
seconds: it joins small rocks together, so its sizes come out too coarse.

### The scale matters most

Every size is proportional to the scale. Put two matte magenta balls, 0.25 m across, on the rock: one near the
camera and one far (see the [photo protocol](docs/photo-protocol.md)). **With no scale object in the photo, Granulo
assumes a default scene width** (14.48 m along the top edge of the photo, 2.41 m along the bottom). That lets you try
it on any photo, but the sizes are then only as good as that assumption. You can change it in the Scale step, or with
options of the command:

```bash
uv run granulo analyze photo.jpg --sphere 0.30 --sphere-color blue     # balls of another size and colour
uv run granulo analyze photo.jpg --line 100,900,700,880,2.5            # a 2.5 m rod, from pixel 100,900 to 700,880
```

### Optional: Cellpose-SAM engine

It draws the best outlines, at about 6 minutes per photo on a CPU, and it runs the models you train with the training
kit. Install it with `uv sync --extra cellpose`. Its model, about 1.2 GB, downloads on first use. Read the licence
note under [Limits and licences](#limits-and-licences) first.

### Sharing one installation

`uv run granulo serve --host 0.0.0.0` makes the app reachable from other computers on your network. It has no user
accounts: everyone who can reach it sees, changes and deletes the same photos. Use it only on a network you trust, and
never put it on the public internet like this.

## Using the web app

1. **Projects.** A project holds photos of the same rock, which are merged into one result.
2. **Photos.** JPEG, PNG, WebP, TIFF or HEIC. Five or more per project are recommended.
3. **Each photo** has five steps. *Skip this step (use the default)* skips one; *Use defaults for all steps* skips
   them all.
   - **Scale:** confirm the balls the app found or click them in the photo, and set their diameter (0.25 m unless you
     change it); or draw a known length, or set the scale by hand. After a change of scale, detect again.
   - **Area:** keep the default area (the whole photo less what is clearly not rock), or edit its outline.
   - **Detect:** run the engine in the background; you can carry on with other photos.
   - **Review:** the photo and its outlines side by side; correct the outlines in either.
   - **Results:** the results of this photo.

   On a phone or tablet, two fingers zoom and move the photo, and one finger uses the chosen tool.
4. **Results** of the project: P80, P50, mean size and fines %, the grading curve and the fitted models. Values
   marked ≈ come from the fitted model, outside the sizes the photos can measure.
5. **Trends:** results of all projects by date.
6. **Settings:** scale, engine, models, fines size and units. A project can have its own.

## Exports

On a project page, **Report** opens a printable report (print it or save it as PDF from the browser) and **Export**
downloads:

| Export | Content |
|---|---|
| Excel workbook | Summary, grading curve with a native log-scale chart, photos, fragments, imported data, settings |
| CSV tables | Grading curve, photos, fragments, imported data (UTF-8, opens in Excel) |
| All data (JSON) | Everything above in SI units (metres, fractions), for other software |

The same exports are available from the API: `GET /api/v1/projects/{id}/export.xlsx`, `/export/{table}.csv`,
`/export.json` and `/report`.

## Data from other systems

On a project's *Data* tab, or through the API, you can add:

- **Sieving results** (CSV with `size` in mm and `passing` in %): drawn on the grading curve, the best check of the
  photo results.
- **Tonnes per photo** (CSV with `photo` and `tonnes`): weights the photos when they are merged.
- **JSON records** from any other system, stored with the project and exported.

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/sensor-records" -H "Content-Type: application/json" -d '{
  "records": [
    {"kind": "payload", "project": "3480-127", "image": "IMG_0012.jpg", "payload": {"tonnes": 231.5},
     "recorded_at": "2026-12-07T14:30:00-05:00"}
  ]}'
```

The full API is described at http://127.0.0.1:8000/docs while the app runs.

## Command line

```bash
uv run granulo serve --open                       # web app and analysis worker (what start.bat runs)
uv run granulo analyze photo.jpg --out results/   # analyse one photo without the web app
uv run granulo synth --out data/synth             # synthetic muckpile with a known size distribution, for tests
uv run granulo worker                             # run the analysis worker on its own
uv run granulo models list                        # trained models in models/custom
uv run granulo train --help                       # training kit commands (see training/README.md)
uv run granulo --help
```

## Detection engines and trained models

| Engine | Notes |
|---|---|
| `hybrid` (default) | Classical gap detection + SAM 2.1 outlines; best balance on a CPU |
| `classical` | Seconds per photo, for quick previews: sizes come out too coarse |
| `sam2-auto` | SAM 2.1 automatic masks; similar to hybrid, over 4 times slower |
| `cellpose` | Cellpose-SAM, optional; the best outlines, about 4 times the hybrid's time on a CPU |
| `custom:<name>` | A model trained with the kit in [`training/`](training/README.md) |

How they compare on real and synthetic photos: [docs/methods.md](docs/methods.md#5-finding-fragments).

## Documentation

- [docs/methods.md](docs/methods.md): how every number is computed, with formulas and references.
- [docs/photo-protocol.md](docs/photo-protocol.md): how to take the photos, with a field checklist.
- [training/README.md](training/README.md): training a detection model on your own photos, step by step.

## Development

```bash
uv run pytest                          # backend tests
uv run ruff check backend && uv run ruff format --check backend
cd frontend
npm run dev                            # UI with hot reload on http://127.0.0.1:5173 (API calls go to :8000)
npm run typecheck && npm run lint && npm test
npm run gen:api                        # regenerate src/schema.d.ts after changing the API
npm run build                          # rebuild frontend/dist after changing the UI, and commit it
```

After changing the Python dependencies (`uv add`, `uv lock`), run `uv run python scripts/make_requirements.py` to
update `requirements.txt` for pip users; a test fails when it is out of date.

Development needs [Node.js](https://nodejs.org/) 24 (or 22.22 or later) for the UI. Running the app does not: the
built UI in `frontend/dist` is part of the repository.

Layout:

```
backend/granulo/
  api.py worker.py cli.py      web API, background jobs, command line
  imaging.py scale.py          photo loading, quality checks, analysis area; scale references and scale field
  segment*.py                  detection engines (classical, SAM 2.1 hybrid, Cellpose and trained models)
  measure.py psd.py            fragment sizes and sampling weights; grading curves, fines, merging photos
  distributions.py             Swebrec, Rosin-Rammler, Kuz-Ram, GGS, TCM and the fitting
  db.py services.py            database tables and the operations the API and worker share
  export.py report.py          CSV, XLSX and JSON exports; the printable report
  sensors.py training.py       data imports (EXIF, CSV, JSON); training dataset, tiles and evaluation
backend/tests/                 pytest
frontend/src/                  React UI: pages/, workspace/ (the photo steps), api.ts, charts.tsx, components.tsx
training/                      detection-model training kit
scripts/                       engine comparison, printable scale balls, requirements.txt for pip
docs/                          methods and photo protocol
models/                        builtin/ (downloaded, not in git), custom/<name>/ (trained; only model.json is in git)
```

## Limits and licences

- Granulo is released under the [Apache 2.0 licence](LICENSE).
- Photos see only the surface of the rock pile, and fines below the smallest measurable size are estimated. Results
  have been checked on synthetic piles, not yet against sieving of real rock; see
  [Accuracy and limits](docs/methods.md#14-accuracy-and-limits).
- SAM 2.1 (Meta) is released under the Apache 2.0 licence.
- Cellpose is optional. Its package metadata says BSD-3 while its repository shows GPL-3, and its base models were
  trained on data under a non-commercial licence (CC BY-NC). Fine for research and internal evaluation; get a legal
  review before commercial use of the Cellpose engine or of models fine-tuned from it.

## Contact

Questions, feedback or photos to try: jhuarcayar@uni.pe
