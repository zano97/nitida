> A checklist from the move away from the old Streamlit app. Nitida has changed since then: see [`README.md`](../README.md).

# Nitida — Feature parity checklist

This checklist tracks every feature of the legacy Streamlit app (`legacy/app.py`,
9127 lines + `legacy/peak_tracker.py`) to confirm it exists in the new
FastAPI + React architecture.

## Data loading

- [x] Format selector: `Standard` | `Leuven` — `DataPage.tsx` `<FormatSelector>`
- [x] Upload tab (txt/csv/dat, <200 MB) — `<FileUpload>` with drag/drop
- [x] File path tab for large files — `<FilePathInput>`
- [x] Material name input for AI search — `<MaterialNameInput>`
- [x] Downsample checkbox + factor slider (2–10) — `AdvancedOptions`
- [x] Limit points checkbox + number input (10k–1M) — `AdvancedOptions`
- [x] Post-load info: total points, map size, Raman shift range — `<LoadedDataCard>`
- [x] Sample spectrum preview — `<SampleSpectrumPreview>` via `/api/viz/spectrum-plot`
- [x] "Use as sample" for custom sample coords — `<QuickSpectrumViewer>`

## Background subtraction

- [x] Method dropdown: None / polynomial / arPLS / rolling_ball / rubberband / SNIP
- [x] Polynomial: degree slider 1–10 (default 3)
- [x] arPLS: lambda 10–10000 (1000), ratio 0.0001–0.1 (0.001), iterations 1–50 (10)
- [x] Rolling ball: window 5–200 (50), iterations 1–10 (3)
- [x] Rubberband: interpolation points 10–500 (100)
- [x] SNIP: iterations 10–500 (100), smoothing window 1–21 (5), apply smoothing (True)
- [x] Force non-negative checkbox (default True)
- [x] Excluded regions: add with start/end inputs, list with delete, clear all
- [x] 3-panel live preview (debounced 300 ms)
- [x] Metrics: Original Max / BG Max / Corrected Max
- [x] Apply + Reset buttons

## Spectrum cropping

- [x] Min/Max number inputs — `CropPage.tsx`
- [x] Apply / Reset buttons
- [x] Applied AFTER background during fitting (matches legacy)

## Peak detection + fitting (single spectrum)

- [x] Radio: Standard (curve_fit) | Enhanced (lmfit) — auto-default to lmfit
- [x] Mode: auto | manual | literature
- [x] Auto: sensitivity slider 0.01–1.0 (0.05), min peak width 1–50 cm⁻¹ (5.0)
- [x] Manual: num peaks 1–10, per-peak amp/pos/width
- [x] Literature: multiselect once AI results are available
- [x] Rigid constraints checkbox + per-peak amp/pos/width bounds
- [x] Material presets dropdown (Graphene, Silicon, Diamond)
- [x] Fit Peaks button → cosmic-ray removal + robust fit
- [x] **Compare methods button** → runs `curve_fit` (3-tier multi-start) AND `lmfit` (5 algorithms) side-by-side → shows R² / RMSE / time for both
- [x] Results banner with R² + χ²
- [x] Fit statistics expander (chi², redchi, AIC, BIC, nfev)
- [x] Peak results table (#, position, amplitude, FWHM)
- [x] Publication figure panel: title + x/y labels + font sliders + colors
- [x] **Legend names customization** (Data / Fit / Background trace names)
- [x] **Peak assignments UI** (rename peaks to "D band", "G band", etc.)
- [x] Export buttons: PNG, SVG, HTML, CSV

## Map analysis

- [x] "Apply Fit to Entire Map" button — `MapPage.tsx`
- [x] Uses current background + crop + rigid constraints
- [x] `use_reference_point` checkbox
- [x] PeakTracker neighbor/consensus integration (verbatim copy at `backend/core/peak_tracker.py`)
- [x] Progress bar with polling via `/api/map/status/{job_id}`
- [x] Fallback strategies on fit failure (mirror legacy)

## 2D heatmap

- [x] Parameter dropdown: all peak_n_pos/amp/fwhm/ratio/r²/redchi
- [x] Colorscale dropdown with smart defaults (9 options)
- [x] Min/Max value inputs
- [x] Interpolation: None / Smooth (Bicubic, `zoom` order 3) / Smooth (Gaussian, σ=1.0)
- [x] Title + x/y/colorbar labels with LaTeX (HTML-based)
- [x] Font sliders: title 8–48 (20), axes 8–32 (16), ticks 6–24 (12), colorbar 8–24 (14)
- [x] Advanced toggles: grid / hover / high-res / free zoom
- [x] Profile cut: direction radio + coord input + generate — `<ProfileCutTool>`
- [x] View spectrum at coordinates (3 tabs: Original / Processed / Fitted)
- [x] **Refit single point from spectrum viewer** with per-peak parameter sliders (amplitude, position, width) + global baseline — pre-filled from current fit → updates map in place
- [x] Export CSV (single param), XLSX (all params, sheet names ≤31)
- [x] Export PNG high-res
- [x] Export HTML interactive
- [x] Custom parameter calculator: available list, quick templates, safe `eval` sandbox (numpy whitelist)

## 3D surface plot

- [x] Parameter dropdown — `<SurfacePanel>`
- [x] Downsample toggle + max points slider 1k–50k (10k)
- [x] NaN handling (`np.nanmean` fill)
- [x] Colorscale dropdown (Viridis/Plasma/Inferno/Turbo/Blues/Greys)
- [x] Camera presets: Publication (45°), Top, Side, Front, Isometric, Custom
- [x] Custom camera: eye_x/y/z sliders (-2.5 to 2.5, 0.05 step)
- [x] Contour lines toggle
- [x] Surface opacity 0.7–1.0 (1.0)
- [x] **Title + X/Y/Z labels with LaTeX (HTML tags)**
- [x] **Font size sliders: title (8–48), axes (8–32), ticks (6–24)**
- [x] **cmin/cmax colorbar range inputs**
- [x] Export HTML / SVG / PNG

## AI / Literature search

- [x] Claude + Brave API key inputs (password) — `AIPage.tsx`
- [x] Save keys button → `/api/ai/keys`
- [x] Keys status indicator (never returns the keys)
- [x] Material name input
- [x] Run literature search button → background job
- [x] Progress bar + polling via `/api/ai/status/{job_id}`
- [x] Results: analysis markdown, peaks table, publications list with URLs
- [x] "Use peaks for fitting" button → copies to `appStore.literaturePeaks`
- [x] Graceful 503 if `anthropic/scholarly/PyPDF2/bs4` missing

## Settings management

- [x] Export preset (JSON download with custom name) — `SettingsPage.tsx`
- [x] Import preset file uploader with JSON preview
- [x] Apply / Cancel buttons
- [x] Built-in presets dropdown (Graphene, Silicon, Diamond) + Load / Preview

## UI / UX polish

- [x] Light / Dark / System theme toggle — `ThemeProvider` + `<Header>`
- [x] Responsive sidebar (collapsible on mobile)
- [x] Step progress bar (Data → Background → Fit → Map)
- [x] Loading overlay with the legacy `Loading_page_loop.gif`
- [x] Toast notifications (via `sonner`) on mutations
- [x] Error boundary around the routes
- [x] Sticky header with system status + API keys indicator
- [x] Session persistence via `X-Session-ID` + localStorage

## Backend bug fixes (over the starting state)

- [x] Renamed `backend/io/` → `backend/io_utils/` (stdlib conflict)
- [x] Fixed `from io_.file_loader` → `from io_utils.file_loader` in `routes_data.py`
- [x] Created missing `backend/core/map_analysis.py` (port from `app.py:1710-2210` + `3943-4157`)
- [x] Copied `peak_tracker.py` into `backend/core/peak_tracker.py`
- [x] Created missing `backend/api/routes_visualization.py` (11 endpoints)
- [x] Created missing `backend/api/routes_settings.py`
- [x] Created missing `backend/api/routes_ai.py`
- [x] Created `backend/utils/latex.py` (ported `format_latex_for_plotly`)
- [x] Fixed float-equality lookup bug in `routes_map.py` refit-point
- [x] Hardened `eval()` sandbox in `routes_map.py` custom-parameter (numpy whitelist)
- [x] Added `SessionData.reset_processing()` + `SessionData.apply_dict()` helpers

## Launcher + testing

- [x] `./run.sh` single-command launcher (backend + frontend + auto browser)
- [x] `./run.sh --backend-only` / `--frontend-only` / `--no-install` / `--no-browser`
- [x] Cleanup on Ctrl+C via `trap`
- [x] `Makefile` convenience targets: `dev`, `test`, `build`, `install`, `clean`, `legacy`
- [x] `backend/tests/conftest.py` with session-preserving TestClient fixture
- [x] `backend/tests/test_smoke.py` — every router has at least one smoke test
- [x] `backend/tests/test_workflow.py` — full E2E workflow (10 tests passing)
- [x] `backend/tests/fixtures/small_map_standard.txt` — 3×3 synthetic graphene map

## Legacy file migration

- [x] `legacy/app.py` (9127 lines, preserved for reference)
- [x] `legacy/peak_tracker.py` (234 lines)
- [x] `legacy/requirements.txt` (Streamlit-based old deps)
- [x] `Loading_page_loop.gif` kept at repo root AND copied to `frontend/public/`

## Fit methods — clarification

The legacy app has **exactly 2 fit methods** exposed in the UI:

1. **Enhanced (lmfit)** — `robust_multi_peak_fit_lmfit` (lmfit library)
   - Uses 5 progressive optimization algorithms: `leastsq`, `least_squares`, `powell`, `nelder`, `differential_evolution`
   - Physical validity checks + quality scoring + early stopping on excellent fits

2. **Standard (curve_fit)** — `fit_multi_peaks` (scipy.optimize.curve_fit)
   - Uses a **3-tier multi-start strategy**: fast (trf/dogbox) → medium (with perturbation + 3 starts) → robust (with bound relaxation + 5 starts)
   - This multi-tier scipy path is often **FASTER** than lmfit and sometimes produces **BETTER R²** on difficult spectra because of the multi-start perturbation
   - Available via the Fit page's Compare button to benchmark against lmfit

There is no "third secret method" in the legacy code — the two paths above cover all optimization strategies. The dispatcher `robust_multi_peak_fit` simply chooses between lmfit (if available) and curve_fit. All three functions are exported from `backend/core/fitting.py` and wired to `/api/fitting/fit` (+ `/api/fitting/compare` for head-to-head).
