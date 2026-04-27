# Spectra — Windows build script (PyInstaller)
#
# Usage (from repo root, PowerShell):
#     .\scripts\build-windows.ps1
#
# Output: dist\Spectra\Spectra.exe  and  dist\Spectra-<version>-windows.zip
#
# Prerequisites (install ONCE via the one-shot setup script):
#     .\scripts\setup-windows.ps1
# That installs Python, Node, and all project dependencies. The build
# additionally requires PyInstaller:
#     backend\.venv\Scripts\python.exe -m pip install `
#         'pyinstaller>=6.10' 'pyinstaller-hooks-contrib>=2024.9'
#
# We build with PyInstaller (not Nuitka) because numba's @njit JIT needs
# to introspect Python bytecode at runtime — which PyInstaller preserves
# (ships plain .pyc + the CPython interpreter) and Nuitka destroys (AOT
# compiles to C). Switching to PyInstaller fixed UMAP/map-analysis
# slowness in bundles caused by @njit decorators silently degrading.
#
# The resulting .exe is NOT signed. Windows SmartScreen will prompt
# users with "Windows protected your PC" — they click "More info →
# Run anyway". Buying an EV Code Signing certificate (~$300/year)
# would remove this warning.

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$root = Get-Location

# Prefer the venv Python created by setup-windows.ps1 so the build uses
# the same dependency set we tested in dev, not whatever is on PATH.
$venvPython = Join-Path $root "backend\.venv\Scripts\python.exe"
$venvPyi = Join-Path $root "backend\.venv\Scripts\pyinstaller.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "backend\.venv not found - run .\scripts\setup-windows.ps1 first." -ForegroundColor Red
    exit 1
}
if (-not (Test-Path $venvPyi)) {
    Write-Host "PyInstaller not installed in backend\.venv. Run:" -ForegroundColor Red
    Write-Host "  $venvPython -m pip install 'pyinstaller>=6.10' 'pyinstaller-hooks-contrib>=2024.9'" -ForegroundColor Red
    exit 1
}

$appName = "Spectra"
$pkgJson = Get-Content "frontend\package.json" -Raw | ConvertFrom-Json
$version = $pkgJson.version
$distDir = Join-Path $root "dist"
$workDir = Join-Path $root "build\pyi-work"
$artifact = Join-Path $distDir "$appName-$version-windows.zip"

Write-Host "================================================================"
Write-Host "  Spectra - Windows build (PyInstaller) - v$version"
Write-Host "================================================================"

# ---- 1. Frontend production bundle --------------------------------
Write-Host "[1/4] Building frontend (Vite production)..."
Push-Location frontend
npm install --silent
npm run build
Pop-Location

# ---- 1b. Regenerate brand icon (.ico) -----------------------------
Write-Host "[1b/4] Regenerating brand icon..."
& $venvPython scripts\gen-icons.py

# ---- 2. PyInstaller --onedir build --------------------------------
Write-Host "[2/4] Building with PyInstaller (~3-5 min)..."
if (Test-Path $distDir) { Remove-Item $distDir -Recurse -Force }
if (Test-Path $workDir) { Remove-Item $workDir -Recurse -Force }
New-Item -ItemType Directory -Path $distDir | Out-Null
New-Item -ItemType Directory -Path $workDir | Out-Null

& $venvPyi `
    --clean --noconfirm `
    --distpath $distDir `
    --workpath $workDir `
    (Join-Path $root "build\spectra.spec")

$appDir = Join-Path $distDir $appName
$appExe = Join-Path $appDir "$appName.exe"
if (-not (Test-Path $appExe)) {
    Write-Host "ERROR: expected $appExe but it's missing" -ForegroundColor Red
    exit 1
}

# ---- 3. Pre-warm numba JIT cache ---------------------------------
# Run UMAP once in the venv so numba compiles + caches the ~50
# @njit(parallel=True, cache=True) functions of pynndescent and
# umap.layouts. Ship the .nbc/.nbi alongside Spectra.exe under
# numba-cache-prebuilt\. On first launch the launcher seeds the
# per-user NUMBA_CACHE_DIR so the customer's FIRST UMAP is already
# fast — no 30-60s cold compile wait.
Write-Host "[3/4] Pre-warming numba JIT cache..."
$cachePrewarmed = Join-Path $workDir "numba-cache-prebuilt"
if (Test-Path $cachePrewarmed) { Remove-Item $cachePrewarmed -Recurse -Force }
& $venvPython (Join-Path $root "scripts\prewarm-numba-cache.py") $cachePrewarmed
if ($LASTEXITCODE -eq 0) {
    $dstPrewarm = Join-Path $appDir "numba-cache-prebuilt"
    if (Test-Path $dstPrewarm) { Remove-Item $dstPrewarm -Recurse -Force }
    Copy-Item -Path $cachePrewarmed -Destination $dstPrewarm -Recurse
    $nbcCount = (Get-ChildItem -Path $dstPrewarm -Filter '*.nbc' -Recurse).Count
    Write-Host "  [ok] prewarmed cache shipped ($nbcCount .nbc files)" -ForegroundColor Green
} else {
    Write-Host "  WARN: prewarm failed - first UMAP run will be slow for users." -ForegroundColor Yellow
}

# ---- 3b. OpenMP DLL sanity check ---------------------------------
# pynndescent (under UMAP) uses numba.prange. PyInstaller usually
# bundles libiomp5md.dll automatically via the numpy hook, but warn
# loudly if not — numba would fall back to the sequential workqueue
# layer and UMAP becomes painfully slow.
$ompCandidates = @("libiomp5md.dll", "libomp.dll", "vcomp140.dll")
$ompFound = $false
foreach ($dll in $ompCandidates) {
    if (Get-ChildItem -Path $appDir -Filter $dll -Recurse -ErrorAction SilentlyContinue) {
        Write-Host "  [ok] Found OpenMP runtime: $dll" -ForegroundColor Green
        $ompFound = $true
        break
    }
}
if (-not $ompFound) {
    Write-Host "  WARN: No OpenMP runtime DLL found in $appDir." -ForegroundColor Yellow
    Write-Host "        UMAP may be slow (numba falls back to sequential workqueue)." -ForegroundColor Yellow
}

# ---- 4. Zip the folder for distribution --------------------------
Write-Host "[4/4] Creating zip for distribution..."
Compress-Archive -Path $appDir -DestinationPath $artifact -Force

$size = [math]::Round((Get-Item $artifact).Length / 1MB, 1)

Write-Host ""
Write-Host "================================================================"
Write-Host "  Done."
Write-Host "  Artifact: $artifact  ($size MB)"
Write-Host ""
Write-Host "  To test locally:"
Write-Host "      & `"$appExe`""
Write-Host ""
Write-Host "  To distribute: send the zip. The customer extracts the folder"
Write-Host "  anywhere (e.g. C:\Program Files\Spectra), then double-clicks"
Write-Host "  Spectra.exe. On first launch SmartScreen asks:"
Write-Host "      'Windows protected your PC'  ->  More info  ->  Run anyway"
Write-Host "================================================================"
