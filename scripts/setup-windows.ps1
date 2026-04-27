# Spectra — Windows one-shot setup script
#
# Usage (from repo root, PowerShell as normal user):
#     .\scripts\setup-windows.ps1
#
# What it does:
#   1. Installs Python 3.12 and Node.js LTS via winget (skips if already present).
#   2. Creates backend\.venv and pip-installs backend/requirements.txt + PyInstaller.
#   3. Runs npm install in frontend\.
#
# Run this ONCE per machine. After that, `.\scripts\build-windows.ps1` works.
#
# Note: you may be prompted to accept winget source agreements on first run.

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$root = Get-Location

function Write-Step($text) {
    Write-Host "`n==> $text" -ForegroundColor Cyan
}

# ---- 1. winget check ------------------------------------------------
if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    Write-Host "winget not found. Install 'App Installer' from the Microsoft Store first, then re-run." -ForegroundColor Red
    exit 1
}

# ---- 2. Python 3.12 -------------------------------------------------
Write-Step "Checking Python 3.12..."
$py = $null
foreach ($cmd in @("py -3.12", "python3.12", "python")) {
    try {
        $probe = & cmd /c "$cmd --version 2>&1"
        if ($probe -match "Python 3\.(1[2-9]|[2-9][0-9])") {
            $py = $cmd
            Write-Host "  found: $probe" -ForegroundColor Green
            break
        }
    } catch {}
}
if (-not $py) {
    Write-Host "  Installing Python 3.12 via winget..." -ForegroundColor Yellow
    winget install --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
    # Refresh PATH so the next commands see python.exe
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    $py = "python"
    Write-Host "  Python 3.12 installed." -ForegroundColor Green
}

# ---- 3. Node.js LTS -------------------------------------------------
Write-Step "Checking Node.js..."
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Host "  Installing Node.js LTS via winget..." -ForegroundColor Yellow
    winget install --id OpenJS.NodeJS.LTS --silent --accept-package-agreements --accept-source-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    Write-Host "  Node.js installed." -ForegroundColor Green
} else {
    $nv = & node --version
    Write-Host "  found: Node $nv" -ForegroundColor Green
}

# ---- 4. Backend venv + requirements + PyInstaller ------------------
# Test for .venv\Scripts\python.exe (not just the directory), so a leftover
# empty .venv folder from a previous failed run doesn't skip creation and
# leave us with a broken environment.
Write-Step "Creating backend virtual environment..."
Push-Location backend
$venvPython = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    if (Test-Path ".venv") {
        Write-Host "  existing .venv is incomplete — removing" -ForegroundColor Yellow
        cmd /c "rmdir /s /q .venv"
    }
    & cmd /c "$py -m venv .venv"
    if (-not (Test-Path $venvPython)) {
        Write-Host "  venv creation failed — $venvPython not produced." -ForegroundColor Red
        Write-Host "  Check that '$py' is Python 3.12+ and re-run." -ForegroundColor Red
        exit 1
    }
    Write-Host "  Created backend\.venv" -ForegroundColor Green
} else {
    Write-Host "  backend\.venv already exists and looks valid" -ForegroundColor Green
}

Write-Step "Installing backend Python dependencies..."
& $venvPython -m pip install --upgrade pip setuptools wheel
& $venvPython -m pip install -r requirements.txt

Write-Step "Installing PyInstaller + Pillow + pywebview (build + runtime tooling)..."
# PyInstaller packages the app. pyinstaller-hooks-contrib has the maintained
# hooks for numba/llvmlite/umap/pynndescent that make the scientific stack
# "just work" in a frozen build. Pillow is used by scripts\gen-icons.py for
# the .ico generation. pywebview drives the native window shell.
& $venvPython -m pip install 'pyinstaller>=6.10' 'pyinstaller-hooks-contrib>=2024.9' pillow pywebview

Pop-Location

# ---- 5. Frontend npm install ---------------------------------------
Write-Step "Installing frontend npm dependencies..."
Push-Location frontend
npm install
Pop-Location

# ---- 6. Done --------------------------------------------------------
Write-Host "`n================================================================" -ForegroundColor Green
Write-Host "  Setup complete." -ForegroundColor Green
Write-Host "================================================================"
Write-Host "  To run in dev mode (for testing the app before building):"
Write-Host "      .\backend\.venv\Scripts\python.exe backend\launcher.py"
Write-Host "      (frontend/dist must be built first: cd frontend; npm run build)"
Write-Host ""
Write-Host "  To build the distributable .exe:"
Write-Host "      .\scripts\build-windows.ps1"
Write-Host "================================================================"
