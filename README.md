# Nitida

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![React](https://img.shields.io/badge/React-18-61dafb.svg)](https://react.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-Commercial-e28165.svg)](LICENSE)

Advanced Raman spectroscopy analysis suite with multi-peak fitting, spatial mapping, and a local AI research assistant powered by Ollama.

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
  - [6. AI Research Assistant](#6-ai-research-assistant)
  - [7. Settings & Export](#7-settings--export)
- [Architecture](#architecture)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License](#license)

---

## Features

### Spectral Analysis
- **Multi-peak deconvolution** with Lorentzian, Gaussian, and Pseudo-Voigt profiles
- **Five background subtraction methods**: Polynomial, arPLS, Rolling Ball, Rubberband, SNIP
- **Automatic peak detection** with adaptive sensitivity, or manual peak placement
- **Rigid constraints** for peak positions, amplitudes, and widths
- **Dual fitting engines**: scipy `curve_fit` and `lmfit` for robust convergence
- **Cosmic ray removal** with automatic spike detection

### Spatial Mapping
- **2D heatmaps** for any fitted parameter (position, amplitude, FWHM, custom ratios)
- **3D surface plots** with configurable camera angles and contour overlays
- **Profile cuts** along any axis (vertical, horizontal, mean projections)
- **Custom parameters** via mathematical expressions (e.g. `peak1_amp / peak2_amp` for I<sub>D</sub>/I<sub>G</sub>)
- **Single-point refit** to correct individual map points without re-running the full analysis

### AI Research Assistant
- **Fully local** — runs on your machine via [Ollama](https://ollama.com), no API keys needed
- **Literature search** — searches Google Scholar and downloads papers via Sci-Hub automatically
- **Agentic workflow** — the AI reads papers, extracts Raman peak data, and compares with your spectrum
- **Visual analysis** — generates and displays your fitted spectrum and heatmaps directly in the chat
- **Interactive heatmap selection** — popup dialog lets you choose which map parameters to visualise
- **PDF viewer** — click any cited paper to read the full PDF in a built-in viewer

### Publication-Ready Output
- **Export formats**: PNG (2x resolution), SVG (vector), HTML (interactive)
- **Data export**: CSV, Excel (multi-sheet), JSON
- **Full label control** with LaTeX/HTML notation support (I<sub>D</sub>/I<sub>G</sub>, cm<sup>-1</sup>)
- **Configurable fonts** for title, axes, ticks, legend, and colorbar
- **8+ scientific color scales** (Viridis, Plasma, Inferno, Hot, RdBu, etc.)

### Settings Management
- **Export/import** complete analysis configurations as JSON
- **Built-in presets** for common materials (Graphene, Silicon, Diamond)
- **Reproducible workflows** — share settings files with colleagues

---

## Installation

### Prerequisites

| Requirement | Version | Purpose |
|---|---|---|
| **Python** | 3.10+ | Backend server and scientific computing |
| **Node.js** | 18+ | Frontend build tooling |
| **Ollama** | any | Local AI model (optional, for AI features) |

### Step 1 — Clone the repository

```bash
git clone https://github.com/zano97/Raman_program.git
cd Raman_program
```

### Step 2 — Install Ollama (optional, for AI features)

```bash
# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows
# Download from https://ollama.com/download
```

Pull the AI model (first time only, ~3 GB download):

```bash
ollama pull gemma4:e4b
```

### Step 3 — Launch

```bash
chmod +x run.sh
./run.sh
```

The launcher script automatically:
1. Finds Python 3.10+ on your system
2. Creates a virtual environment and installs backend dependencies
3. Installs frontend dependencies via npm
4. Starts the Ollama server (if installed)
5. Launches the FastAPI backend on `http://localhost:8000`
6. Launches the React frontend on `http://localhost:5173`
7. Opens your browser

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
2. Upload your Raman data file (CSV or Leuven format)
3. Subtract the background (sidebar: Background)
4. Crop to the spectral region of interest (sidebar: Crop)
5. Fit peaks (sidebar: Peak Fit) — auto-detect or manually place peaks
6. If you have a spatial map, run Map Analysis to generate heatmaps
7. Open the AI Assistant to search literature and interpret your results

---

## Usage Guide

### 1. Load Data

Navigate to the **Data** page (first sidebar item).

**Supported formats:**

| Format | Structure |
|---|---|
| **Standard** | `x, y, raman_shift, intensity` — one row per spectral point |
| **Leuven** | Transposed matrix with header metadata |
| **Custom** | Configurable column mapping |

**Data modes** (auto-detected):
- **Map mode** — multiple spatial coordinates, each with a full spectrum
- **Single spectrum** — one spectrum without spatial coordinates
- **Collection** — multiple spectra without spatial structure

For large files (>100 MB), use the file path input instead of drag-and-drop upload. Downsampling options are available in advanced settings.

### 2. Background Subtraction

Navigate to **Background** in the sidebar.

Choose from five methods:

| Method | Best for | Key parameter |
|---|---|---|
| **Polynomial** | Smooth, slowly varying backgrounds | `degree` (1-12) |
| **arPLS** | Fluorescence backgrounds | `lambda` (smoothness), `ratio` |
| **Rolling Ball** | Broad, curved backgrounds | `window_size` |
| **Rubberband** | Convex hull estimation | `num_points` |
| **SNIP** | Complex, multi-component backgrounds | `iterations` |

**Excluded regions**: Define spectral ranges (e.g. 1300-1400 cm<sup>-1</sup>) to protect strong peaks from affecting the background fit. Click "Add region" and set the boundaries.

**Cosmic ray removal**: Enabled by default. Automatically detects and removes sharp spikes caused by cosmic ray events.

Preview the result in real time before applying.

### 3. Spectral Cropping

Navigate to **Crop** in the sidebar.

Set the Raman shift range to focus on your region of interest. This affects all subsequent analysis (fitting, mapping). Use the interactive sliders or type exact values.

### 4. Peak Fitting

Navigate to **Peak Fit** in the sidebar.

**Peak shapes:**

| Shape | Parameters | When to use |
|---|---|---|
| **Lorentzian** | amplitude, position, HWHM | Natural linewidth of Raman peaks |
| **Gaussian** | amplitude, position, sigma | Instrument-broadened peaks |
| **Pseudo-Voigt** | amplitude, position, FWHM, eta | Mixed broadening (eta=0 Gaussian, eta=1 Lorentzian) |

**Peak detection modes:**
- **Automatic** — adaptive algorithm detects peaks based on prominence and SNR. Adjust sensitivity and minimum width.
- **Manual** — specify the number of peaks. Click on the spectrum to place initial guesses, or let the algorithm distribute them.
- **Literature** — use peaks from the AI assistant's literature search as initial positions.

**Fitting engines:**
- **lmfit** (recommended) — constrained optimization with parameter bounds, better convergence for overlapping peaks
- **curve_fit** — scipy's standard least-squares, faster but less robust

**Rigid constraints**: Enable per-peak constraints on amplitude range, position range, and width range. Useful for forcing a peak to stay near a known literature value.

The fit result shows R-squared, reduced chi-squared, and per-peak parameters (position, amplitude, FWHM). Individual peak components are plotted as dashed lines.

### 5. Map Analysis

Navigate to **Map Analysis** in the sidebar (available only for map-mode data).

This applies your current fitting configuration (peak shape, number of peaks, constraints) to every spatial point in the map. The analysis runs in a background thread with a progress bar.

**After completion, you can visualise:**

- **Heatmaps** — spatial distribution of any parameter:
  - Peak positions (`peak1_pos`, `peak2_pos`, ...)
  - Peak amplitudes (`peak1_amp`, `peak2_amp`, ...)
  - Peak widths (`peak1_fwhm`, `peak2_fwhm`, ...)
  - Fit quality (`r_squared`, `redchi`)
  - Custom ratios (e.g. `peak1_amp / peak2_amp`)

- **3D surface plots** — same parameters with adjustable camera, contour lines, opacity

- **Profile cuts** — extract line profiles along X, Y, or arbitrary paths

- **Single-point refit** — click any map point to view its spectrum and re-fit with different parameters without re-running the full map

**Custom parameters**: Define mathematical expressions combining any fitted parameter. For example, `peak1_amp / peak2_amp` creates an I<sub>D</sub>/I<sub>G</sub> ratio map.

### 6. AI Research Assistant

Navigate to **AI Assistant** in the sidebar.

This is a local AI chat interface powered by Ollama. No API keys, no cloud services — everything runs on your machine.

**Setup:**
1. Install Ollama (see [Installation](#installation))
2. The model downloads automatically on first use (~3 GB)
3. Click "Load Model" to activate the AI

**What it can do:**

| Capability | How it works |
|---|---|
| **Literature search** | Searches Google Scholar, downloads papers via Sci-Hub, extracts text |
| **Peak assignment** | Compares your fitted peaks with published literature values |
| **Visual analysis** | Generates and shows your fitted spectrum and heatmaps in the chat |
| **Interactive maps** | Proposes available parameters in a popup — you select which to plot |
| **PDF viewer** | Click any cited paper to read the full PDF in a built-in viewer |
| **Data interpretation** | Discusses your analysis results with scientific context |

**Quick actions** (suggested prompts on the welcome screen):
- *Literature research* — searches papers for your material and provides peak assignments
- *Identify & assign my peaks* — compares your fitted peaks with literature
- *Full analysis summary & maps* — complete report with spectrum and heatmaps
- *Interpret spatial distribution* — analyses your map with multiple heatmaps

**Memory management**: The model loads into GPU/CPU memory only when you click "Load Model" and stays loaded until you click "Unload". This way it doesn't consume resources while you're doing spectral processing.

### 7. Settings & Export

Navigate to **Settings** in the sidebar.

**Export your analysis configuration** as a JSON file that captures:
- Background subtraction method and parameters
- Excluded regions
- Crop range
- Peak positions, constraints, and fitting method
- Number of peaks and peak shape

**Import** a previously saved configuration to reproduce an analysis or share it with colleagues.

**Built-in presets** for common materials provide a quick starting point.

**Figure and data export** is available from each visualisation page:
- Figures: PNG (publication resolution), SVG (vector), HTML (interactive)
- Data: CSV, Excel, JSON

---

## Architecture

Nitida is a modern web application with a decoupled frontend and backend:

```
Frontend (React 18 + TypeScript + Vite)
  ├── Radix UI components + Tailwind CSS
  ├── Plotly.js for interactive charts
  ├── TanStack React Query for data fetching
  ├── Zustand for client state
  └── Communicates via REST API + SSE streaming

Backend (FastAPI + Python)
  ├── NumPy / SciPy / lmfit for scientific computing
  ├── Plotly + Kaleido for server-side figure generation
  ├── Ollama for local AI inference
  ├── scholarly + Sci-Hub for literature retrieval
  └── Session-based state management (in-memory)
```

The application runs entirely on your local machine. No data is sent to external servers (except Google Scholar queries and Sci-Hub downloads when using the AI assistant's literature search).

---

## Configuration

### Ollama Settings

The launcher configures Ollama with these optimised settings:

| Variable | Value | Purpose |
|---|---|---|
| `OLLAMA_NUM_PARALLEL` | 1 | Single request at a time (saves memory) |
| `OLLAMA_MAX_LOADED_MODELS` | 1 | Only one model in memory |
| `OLLAMA_KEEP_ALIVE` | -1 | Model stays loaded until explicitly unloaded |
| `OLLAMA_FLASH_ATTENTION` | 1 | Faster inference |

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
| `Python 3.10+ not found` | Install Python 3.10 or newer. The launcher searches `python3.13` down to `python3.10`. |
| `lmfit not available` | Run `pip install lmfit` in the virtual environment (`.venv/bin/pip install lmfit`). The app falls back to `curve_fit` but lmfit is strongly recommended. |
| AI features unavailable | Install Ollama from [ollama.com](https://ollama.com) and run `ollama pull gemma4:e4b`. |
| Ollama server won't start | Check if another instance is running: `lsof -i:11434`. Kill it or let the launcher detect it. |
| Large files load slowly | Use the file path input instead of upload. Enable downsampling in advanced options. |
| Peak fitting fails to converge | Try lmfit instead of curve_fit. Subtract background first. Reduce the number of peaks. Enable rigid constraints. |
| Heatmap shows noise/outliers | Use the AI assistant — it sets colorbar limits using P5/P95 percentiles to exclude outliers. Or manually adjust min/max in the heatmap controls. |
| Blank page after start | Wait for both backend (port 8000) and frontend (port 5173) to be ready. Check the terminal for error messages. |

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

# Release: push a tag (draft test build first, then the real one)
git tag v2.0.1-test && git push origin v2.0.1-test   # draft — inspect, then delete
git tag v2.0.1      && git push origin v2.0.1         # published release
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

For questions, issues, or licensing: **michele.zanotti@orizon.one**
