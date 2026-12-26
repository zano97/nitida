# Nitida

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![React](https://img.shields.io/badge/React-18-61dafb.svg)](https://react.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-Commercial-e28165.svg)](LICENSE)

Raman spectroscopy analysis on your own computer: background, peak fitting, maps, multivariate statistics, and an assistant that answers questions about your data and names the papers it relies on.

> **Proprietary software.** This repository contains the source code of Nitida,
> distributed commercially under the EULA in [`LICENSE`](LICENSE). Do not
> redistribute or share outside the authorized contributors.

<img src="Loading_page_loop.gif" alt="Nitida" style="width:600px;">

---

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
  - [1. Load Data](#1-load-data)
  - [2. Background Subtraction](#2-background-subtraction)
  - [3. Spectral Cropping](#3-spectral-cropping)
  - [4. Peak Fitting](#4-peak-fitting)
  - [5. Map Analysis](#5-map-analysis)
  - [6. Multivariate Analysis](#6-multivariate-analysis)
  - [7. Assistant](#7-assistant)
  - [8. Workspaces, Presets & Export](#8-workspaces-presets--export)
- [Architecture](#architecture)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License](#license)

---

## Features

### Spectral Analysis
- **Multi-peak fitting** with Lorentzian, Gaussian and pseudo-Voigt peaks; every width on screen is a FWHM
- **Five background methods**: polynomial, arPLS, rolling ball, rubberband, SNIP
- **Automatic peak detection**, or peaks placed by clicking on the spectrum
- **Limits** for the position, width and height of every peak, typed one by one or given to all peaks at once: no fit goes outside them
- **Two fitting engines**: *Enhanced* tries many starting points, *Standard* one
- **Cosmic ray removal**

### Spatial Mapping
- **Every spectrum of a map fitted in seconds** (441 pixels with 5 peaks: about 1 s on an Apple M4 Max)
- **2D heatmaps** of any fitted parameter, and of your own formulas (e.g. `peak1_amp / peak2_amp` for I<sub>D</sub>/I<sub>G</sub>)
- **3D surfaces** and **profile cuts**
- **Refit of single pixels** without running the map again
- Pixels in which a peak does not rise above the noise can be hidden

### Multivariate Analysis
- **Components** (PCA, NMF, VCA, MCR-ALS, UMAP, t-SNE), **clusters**, **correlation** and **classes** (PLS-DA and others)

### Assistant
- **Understands questions in your own words** (English, Italian, German, French, Spanish), calls the right function of the program and shows its result
- **Names the paper behind every statement**; the references can be copied, or saved for Zotero, Mendeley and LaTeX
- **Looks up unknown peaks in papers**, if you switch that on, and shows how many of them agree, each with its sentence
- **Nothing to install**: it needs no graphics card, no account and no API key, and it never writes free text

### Workspaces
- **Every analysis is saved by itself**, with its fit, its map and its multivariate results, and is there again after a restart
- **Several analyses side by side** in tabs, also while a map is running in one of them

### Publication-Ready Output
- **Export formats**: PNG (2x resolution), SVG (vector), HTML (interactive)
- **Data export**: CSV, Excel (multi-sheet), JSON
- **Full label control** with LaTeX/HTML notation support (I<sub>D</sub>/I<sub>G</sub>, cm<sup>-1</sup>)
- **Configurable fonts** for title, axes, ticks, legend and colour bar
- **8+ scientific colour scales** (Viridis, Plasma, Inferno, Hot, RdBu, etc.)

### Presets
- **Peaks, limits, background and crop under one name**, applied to another file with one click
- **Files to share** with colleagues; built-in presets for common materials

---

## Installation

### Prerequisites

| Requirement | Version | Purpose |
|---|---|---|
| **Python** | 3.12+ | Backend server and scientific computing |
| **Node.js** | 18+ | Frontend build tooling |

### Step 1 — Clone the repository

```bash
git clone https://github.com/zano97/Raman_program.git
cd Raman_program
```

### Step 2 — Launch

```bash
chmod +x run.sh
./run.sh
```

The launcher script automatically:
1. Finds Python 3.12+ on your system
2. Creates a virtual environment and installs backend dependencies
3. Installs frontend dependencies via npm
4. Launches the FastAPI backend on `http://localhost:8000`
5. Launches the React frontend on `http://localhost:5173`
6. Opens your browser

That's it. No manual pip install, no separate terminal windows.

### Launcher flags

```bash
./run.sh                   # Full start + open browser
./run.sh --no-install      # Skip dependency checks (faster restart)
./run.sh --no-browser      # Don't auto-open the browser
./run.sh --backend-only    # Only start the FastAPI server
./run.sh --frontend-only   # Only start the Vite dev server
```

---

## Quick Start

1. Run `./run.sh`
2. Load your Raman data file: a map, a single spectrum or a collection
3. Subtract the background (sidebar: Background)
4. Crop to the region of interest (sidebar: Crop)
5. Fit the peaks (sidebar: Peak Fit): detect them, click them or type them
6. For a map, fit every spectrum with the same table (sidebar: Map)
7. Ask the Assistant whether the fit can be trusted, what the peaks are and what they say about the sample

---

## Usage Guide

### 1. Load Data

Choose a file on the **Data** page, or drop it there: it is loaded at once.

**Text files** (`.txt`, `.csv`, `.dat`; decimal points or commas)

| Layout | Structure |
|---|---|
| **Spectra** | `raman_shift, intensity`; several one after the other are a collection |
| **Numbered spectra** | `number, raman_shift, intensity` |
| **Map, point by point** | `x, y, raman_shift, intensity` |
| **WiRE frames** | `Frame N (Position: X;Y;Z)` or `Frame N`, followed by its points |
| **Table** | The Raman shift in the first column and a spectrum in each of the others (Excel, Origin, WITec), or a spectrum per row after its x and y (LabSpec). The names of the columns are kept |

What pandas, R and spreadsheets add is recognised: numbers of the rows and columns, and quotation marks around the cells.

**Files of the instruments**, recognised from their content: Renishaw `.wdf`/`.wxd`, Bruker OPUS, Thermo
`.spc`/`.spa`, Horiba `.ngs`, Princeton `.spe`, JCAMP-DX, MATLAB `.mat` (also from WITec), NumPy, HDF5/NeXus.

A file is a **map**, a **single spectrum** or a **collection** of spectra; the program finds out which. Files too large
to be dropped on the page are opened by their path, and can be thinned out while they are read.

### 2. Background Subtraction

| Method | Best for |
|---|---|
| **Polynomial** | Smooth, slowly varying backgrounds |
| **arPLS** | Fluorescence. Raise lambda if wide peaks lose height |
| **Rolling Ball** | Broad curves. The window must be wider than the widest peak |
| **Rubberband** | Backgrounds without humps (convex hull) |
| **SNIP** | Narrow peaks on any background. More iterations for wide peaks, fewer if a hump is left |

The preview shows the background, the corrected spectrum and the cosmic rays that were taken out. Two methods can be
compared by clicking from one to the other: nothing changes in the analysis until *Apply*. **Excluded regions** keep
strong peaks from pulling the background up.

### 3. Spectral Cropping

Type the range or click its two ends on the spectrum. Everything after it (fit, map, multivariate) works inside it.

### 4. Peak Fitting

One table holds the peaks, for the single spectrum and for the map: a row can be detected, clicked on the spectrum or
typed, switched off without deleting it, and given a name.

| Shape | When to use |
|---|---|
| **Lorentzian** | Natural line width |
| **Gaussian** | Lines broadened by the instrument |
| **Pseudo-Voigt** | A mixture (eta 0 is Gaussian, 1 is Lorentzian) |

- **Limits**: with *Rigid limits* every peak stays inside its own ranges of position, FWHM and height. One command
  writes them for all the peaks at once. A value that stops at a limit is marked: it is not a measured value.
- Too many peaks in a narrow crop can push the constant baseline far below the spectrum. A notice tells it, because the
  height of a wide peak then says little.
- **Engines**: *Enhanced* starts from many points and keeps the best fit; *Standard* starts from one.
- The files of the results hold the standard errors of the positions, heights and FWHM, the values that stopped at a
  limit and the notices of the fit. The Excel file also has a sheet with the conditions of the fit.

### 5. Map Analysis

Fits every spectrum with the same peaks and limits, then shows any fitted quantity as a heatmap, a 3D surface or a
profile along a row or a column. A click on a pixel opens its spectrum, to look at it or to refit it alone. *Custom
parameters* are formulas such as `peak1_amp / peak2_amp` or `peak2_pos - peak1_pos`. A map can be started without fitting
a single spectrum before: the fit it begins with is then on the Fit page.

The views and the export show the same quantity, with the range of colours that was typed for it, also when its peak has
another number in the next map. A height of 0 means that a pixel does not have that peak: its position and FWHM say
nothing there, and are not counted among the values that stopped at a limit.

Two helps against misleading colours: pixels where a peak does not rise above the noise can be hidden, and values far
from all the others can be left out of the colour scale.

### 6. Multivariate Analysis

Compares all the spectra at once, by the full spectra, by bands or by the fitted peaks: components (PCA, NMF, VCA,
MCR-ALS, UMAP, t-SNE), clusters, correlation and classes. *XLSX* saves a result as an Excel workbook: the scores,
cluster or class of every spectrum, the curves, and how it was made.

The last result of every method is saved with the analysis. A change of the spectra (background, excluded regions, crop,
file) removes them all, a new map only the ones that were made from the map; the page says which ones are gone.

### 7. Assistant

Click a question or write one, in English, Italian, German, French or Spanish. The assistant understands which of its
functions is meant, runs it, and shows the result: whether the fit can be trusted, what the peaks are, what they say
about the sample, maps, clusters, papers, a summary. The answers are in English. "How do I add a peak?" gets the page
where this is done, with a button that opens it.

It is not a chat model. A small neural network (77 MB, part of the program) only chooses the function, or the page; the
numbers come from the analysis, and the sentences from the program. When a question can mean different things it asks.
Reference values carry the number of the paper they come from; hovering it shows the paper. See
[`training/chooser/README.md`](training/chooser/README.md) for how the network was made.

The program has published values for 18 materials ([`backend/ai/bands.py`](backend/ai/bands.py)). For any other one, and
to find papers, it can search the internet. That is switched off until you tick the box on this page, and only the name of
the material with the positions of its peaks, or the words you type, leave the computer:

1. The abstracts of papers are searched at once (OpenAlex; Europe PMC when OpenAlex does not answer).
2. One more click reads whole articles that are open to everybody (PubMed Central), in about half a minute.

The table then shows what papers call each peak, how many of them agree, and the sentence of each. A name in at least two
papers by different authors is printed in bold. That is still no proof that the peak belongs to your sample: see
[`training/peaks/README.md`](training/peaks/README.md) for how often it is right. A firewall has to let through
`api.openalex.org`, `www.ebi.ac.uk` and `pmc-oa-opendata.s3.amazonaws.com`. OpenAlex answers about 100 searches a day for
one internet address, which a whole institute may share; after that Europe PMC takes its place.

### 8. Workspaces, Presets & Export

**Workspaces.** The program starts with all saved analyses, and every change is saved by itself. The tabs on top are the
ones opened since the start, as many as you like. Closing a tab only takes it off the row: the analysis stays among the
workspaces, where it can also be renamed, copied and deleted.

**Presets** (on the Fit and Settings pages) hold the peaks with their limits, the background, the excluded regions and
the crop. They can be written to a file and opened on another computer. Files written by version 2.1 hold no peaks: they
change the background and the crop, and leave the table as it is.

**Export**: figures as PNG, SVG and HTML; data as CSV and Excel.

---

## Architecture

```
frontend/            React 18 + TypeScript + Vite; Plotly.js for the charts
  src-tauri/         the desktop app (Tauri 2, Rust): starts and stops the backend, updates
backend/             FastAPI + Python
  core/              fitting (batched Levenberg-Marquardt in NumPy), background, multivariate methods
  services/          sessions, saved workspaces, maps, reports
  ai/                the assistant: chooser.py picks a function or a task, reports.py writes the answers, howto.py
                     tells where things are done, references.py and bands.py hold the papers and their values
training/chooser/    the questions the small network was trained on, and the script that trains it
training/peaks/      how often the search in papers gives a peak its right name, and the script that measures it
scripts/licences.py  writes the licences of the components that Settings shows
```

Everything runs on this computer. The program talks to the internet for the licence, for updates, and when papers are
searched.

---

## Configuration

| Variable | Purpose |
|---|---|
| `NITIDA_DATA_DIR` | Where the analyses are saved. Without it, the desktop app uses the folder `one.nitida` in the application data of the user, and `./run.sh` saves nothing |
| `NITIDA_PORT` | Port of the backend (8000) |

### File Format Details

**Standard format** — CSV with four columns:

```csv
x_coord,y_coord,Raman_shift,Intensity
0,0,100,1500
0,0,101,1520
0,1,100,1480
```

**Leuven format** — transposed matrix with metadata header. Contact the developer for specification details.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `Python 3.12+ not found` | Install Python 3.12 or newer. |
| A large file loads slowly | Open it by its path, and keep only one point in every few while it is read (advanced options). |
| A fit does not follow the spectrum | Subtract the background first, look at the start curves, or ask the Assistant: it names the signal that no peak describes and the values that stopped at a limit. |
| A few pixels spoil the colours of a heatmap | Use *Leave out outliers*, or tick the box that hides pixels where the peak is not above the noise. |
| Blank page after `./run.sh` | Wait for both servers (ports 8000 and 5173); their messages are in the terminal. |

---

## Desktop app, licensing & releases

Nitida ships as a **Tauri v2** desktop app (Mac/Windows/Linux) with the Python
backend bundled as an offline **sidecar**, sold via **Polar** (Merchant of
Record) — no licensing backend of our own. Builds are produced by GitHub Actions
([`.github/workflows/release.yml`](.github/workflows/release.yml)) and published
as GitHub Releases.

```bash
# Desktop app (after a one-time sidecar freeze — see DISTRIBUTION.md)
cd frontend && npm install && npm run tauri:dev      # dev shell + sidecar
npm run tauri:build                                  # → .dmg / .msi / .AppImage

# Release: push a tag (draft test build first, then the real one; the version: BUILD.md → Versioning)
git tag v2.2.0-test && git push origin v2.2.0-test   # draft — inspect, then delete
git tag v2.2.0      && git push origin v2.2.0         # published release
```

License gate: [`frontend/src/api/license.ts`](frontend/src/api/license.ts)
(Polar validate/activate + offline grace, server-clock trust, clock-rollback
rejection). Full setup — local run, every env var, deploy order — is in
**[`DISTRIBUTION.md`](DISTRIBUTION.md)**. App env template:
[`frontend/.env.example`](frontend/.env.example).

---

## Citation

If you use Nitida in your research, please cite:

```bibtex
@software{nitida,
  title = {Nitida: Advanced Raman Spectroscopy Analysis Suite},
  author = {Michele Zanotti},
  year = {2026}
}
```

---

## License

Nitida is commercial software. Use of the Software is governed by the End User
License Agreement in [`LICENSE`](LICENSE).

Copyright © 2026 Michele Zanotti. All rights reserved.

---

## Contact

For questions, issues, or licensing: **support.nitida@gmail.com**
