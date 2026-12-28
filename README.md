<p align="center"><img src="assets/Nitida.png" alt="" width="88"></p>

<h1 align="center">Nitida</h1>

<p align="center">
  Raman spectroscopy on your own computer: background, peak fitting, maps, multivariate analysis,<br>
  and an assistant that names the paper behind every reference value.
</p>

<p align="center">
  <a href="https://github.com/zano97/nitida-releases/releases/latest"><b>Download</b></a> ·
  <a href="https://nitida-raman.com/guide/nitida-user-guide.html"><b>User guide</b></a> ·
  <a href="https://nitida-raman.com"><b>Website</b></a>
</p>

<p align="center">
  <a href="https://github.com/zano97/nitida-releases/releases/latest"><img src="https://img.shields.io/github/v/release/zano97/nitida-releases?label=version&color=e28165" alt="Version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-e28165" alt="License: AGPL-3.0"></a>
  <a href="https://github.com/zano97/nitida/actions/workflows/tests.yml"><img src="https://github.com/zano97/nitida/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
</p>

![A map of a MoS₂ flake: the distance between its two bands, pixel by pixel](docs/images/map.png)

Nitida takes you from the file of the spectrometer to a figure for your paper. It is open source, runs on macOS, Windows
and Linux, and your spectra stay on your computer.

## What it does

- **Reads the files of the instruments.** Renishaw `.wdf` and `.wxd`, Bruker OPUS, Thermo `.spc` and `.spa`, Horiba
  `.ngs`, Princeton `.spe`, JCAMP-DX, MATLAB (also from WITec), NumPy, HDF5/NeXus, and text tables. Maps come from
  Renishaw, MATLAB, NumPy, HDF5/NeXus and text files: from another instrument, export the map as text.
- **Cosmic rays.** Their spikes are taken out of every spectrum from the start. You can switch that off on the
  *Background* page.
- **Background.** Polynomial, arPLS, rolling ball, rubberband and SNIP. Try them on your spectrum: nothing changes until
  you press *Apply*.
- **Peak fitting.** Lorentzian, Gaussian and pseudo-Voigt peaks, found by the program, clicked on the spectrum or typed.
  With *rigid limits* no fit leaves the range you gave for position, width and height.
- **Maps.** The same peaks on every pixel: 441 pixels with 5 peaks take about a second on an Apple M4 Max. Heatmaps, 3D
  surfaces and profile cuts of every fitted value, and of your own formulas such as `peak2_pos - peak1_pos`.
- **Multivariate analysis.** PCA, NMF, VCA, MCR-ALS, UMAP, t-SNE, clusters, correlation and classes.
- **An assistant.** Ask in English, Italian, German, French or Spanish whether the fit can be trusted, what the peaks are
  and what they say about the sample. The answers, like the whole program, are in English. It is not a chat model: a small
  network chooses what to compute, the numbers come from your analysis, and each reference value carries the paper it
  comes from. It has reference values for graphene, hBN, black phosphorus, MoS₂ and its relatives, silicon, sapphire,
  TiO₂, diamond, GaN, ZnO, SiC, calcite and quartz. For other materials it can look in papers, if you let it search the
  internet.
- **Workspaces.** Every analysis is saved by itself and is there again tomorrow. Several stay open side by side.
- **Export.** Figures as PNG, SVG and interactive HTML, data as CSV and Excel.

<table>
  <tr>
    <td width="50%"><img src="docs/images/peak-fit.png" alt="Fitting three peaks, with their limits and the residuals"></td>
    <td width="50%"><img src="docs/images/surface.png" alt="The height of a band as a 3D surface"></td>
  </tr>
  <tr>
    <td><img src="docs/images/components.png" alt="How much of each of three components is in every pixel of a map, found with MCR-ALS"></td>
    <td><img src="docs/images/assistant.png" alt="Asked how many layers the flake has, the assistant answers from the distance between its two bands, with the numbers of the papers"></td>
  </tr>
</table>

## Install

| System | File | How |
|---|---|---|
| macOS 13.3 or newer, Apple silicon | [`Nitida_…_aarch64.dmg`](https://github.com/zano97/nitida-releases/releases/latest) | Drag Nitida to Applications and open it. macOS stops it the first time: go to **System Settings → Privacy & Security** and click **Open Anyway**. |
| Windows 10 or 11, 64 bit | [`Nitida_…_x64-setup.exe`](https://github.com/zano97/nitida-releases/releases/latest) | Run it. If SmartScreen appears, choose **More info → Run anyway**. On a computer managed by your institution take the `.msi`, which asks for administrator rights. |
| Ubuntu 24.04, Debian 13, or newer | [`Nitida_…_amd64.deb`](https://github.com/zano97/nitida-releases/releases/latest) | In the folder of the download: `sudo apt install ./Nitida_*_amd64.deb` |

**You need a license key, and it is free.** Nitida asks for it the first time it opens. You pay what you want, even
nothing: [get your key](https://nitida-raman.com/#download). Nitida checks the key over the internet when you enter it,
then once a week. If it cannot for ten days, it stops until there is a connection.

The [user guide](https://nitida-raman.com/guide/nitida-user-guide.html) explains every page.

## Run it from the source code

You need Python 3.12, 3.13 or 3.14 (for 3.15 some libraries have no package yet) and Node.js 20 or newer; on Ubuntu and
Debian also the package `python3-venv`. No license key is asked for. If you have Nitida installed too, close it first:
both use port 8000.

```bash
git clone https://github.com/zano97/nitida.git
cd nitida
./run.sh
```

This installs the libraries, starts the engine and the page, and opens <http://localhost:5173>. Both can only be reached
from your own computer. `./run.sh --help` lists the options.

**Your analyses are not saved** when you start it this way, unless you name a folder for them:

```bash
NITIDA_DATA_DIR=~/nitida-analyses ./run.sh
```

`run.sh` is for macOS and Linux. On Windows, clone the repository in the same way and start the two halves in two
PowerShell windows, both opened in the folder `nitida`:

```powershell
cd backend
py -3.12 -m venv .venv        # or -3.13, -3.14: the one you have
.venv\Scripts\python -m pip install -r requirements.txt
$env:NITIDA_DATA_DIR = "$HOME\nitida-analyses"
.venv\Scripts\python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Then open <http://localhost:5173>. Without the line with `NITIDA_DATA_DIR` your analyses are not saved.

[`BUILD.md`](BUILD.md) tells how to build the desktop app, and what to change for a version of your own.

## When it uses the internet

| For | What is sent | When |
|---|---|---|
| License (installed app) | The license key and the number that identifies Nitida, to Polar, which issues the key | When you enter the key, then every 7 days |
| Updates (installed app) | Nothing about you or your data: it asks GitHub for the newest version | At every start |
| Papers | The name of the material with the positions of its peaks, or the words you type, to OpenAlex and Europe PMC. Open articles come from PubMed Central's public store at Amazon | Only after you tick *Search papers on the internet*, until you remove the tick |

Your files, spectra and maps are never sent anywhere. Of a fit only the positions of the peaks are sent, for that search.

## How it is made

```
frontend/            the page: React, TypeScript, Vite, Plotly
  src-tauri/         the desktop app (Tauri 2, Rust): starts and stops the engine, installs updates
backend/             the engine: Python, FastAPI
  core/              fitting (many spectra at once, in NumPy), background, multivariate methods
  io_utils/          readers for the files of the instruments
  services/          open analyses, saved workspaces, maps, reports
  ai/                the assistant, with the reference values and their papers
  tests/             the tests of the engine
training/            how the assistant's network was trained, and how often it is right
scripts/             checks of the packaged app, and the list of the licenses of others
```

How well the assistant does was measured with questions and materials it had never seen:
[understanding questions](training/chooser/README.md), [naming peaks from papers](training/peaks/README.md).

`make test` runs the tests of both halves after `./run.sh` has installed the libraries. On Windows run
`.venv\Scripts\python -m pytest tests -q` in `backend`, then `npx.cmd vitest run` and `npm.cmd run lint` in `frontend`.

## Contributing

Mistakes, ideas and code are welcome: [`CONTRIBUTING.md`](CONTRIBUTING.md). For questions write to
**support.nitida@gmail.com**.

## Cite it

If Nitida helped your research, please cite it, with the version you used (*Settings → About*). *Cite this repository*,
beside this page on GitHub, gives the reference, also as BibTeX. It comes from [`CITATION.cff`](CITATION.cff).

## License

© 2026 Michele Zanotti. Nitida is open source under the [GNU Affero General Public License, version 3](LICENSE)
(`AGPL-3.0-only`). In short, and without replacing its text:

- You may use Nitida for anything, also in a company, and read, change and share its code.
- If you give others a program that contains code of Nitida, or let them use a changed version over a network, you have to
  offer them its complete source code under the same license.
- It comes with no warranty.

**For a product whose source code stays closed you need another license.** Write to support.nitida@gmail.com for a
commercial one.

Versions released up to 2.2.0 came with another license, the one in their files.

The license gives no right to the name Nitida and its logo as trademarks: a changed version that you publish needs its
own. The libraries inside Nitida keep the licenses of their authors, listed in
[`licences.txt`](frontend/public/licences.txt).
