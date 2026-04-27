#!/usr/bin/env bash
# Spectra — macOS one-shot setup script
#
# Usage:  ./scripts/setup-macos.sh
#
# What it does:
#   1. Installs Python 3.12 and Node (via Homebrew) if they're missing.
#   2. Creates backend/.venv and installs backend/requirements.txt + Nuitka.
#   3. Runs npm install in frontend/.
#
# Run this ONCE per machine. After that, `./scripts/build-macos.sh` works.
#
# Note: this script deliberately uses its own venv (backend/.venv) instead of
# whatever Python is on PATH (e.g. miniconda). This keeps the build
# reproducible regardless of your personal Python setup.

set -e

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
NC='\033[0m'

step() { echo -e "\n${CYAN}==> $1${NC}"; }

# ---- 1. Homebrew check ----------------------------------------------
step "Checking Homebrew..."
if ! command -v brew >/dev/null 2>&1; then
    echo -e "${RED}Homebrew not found.${NC} Install from https://brew.sh and re-run."
    exit 1
fi
echo -e "${GREEN}  brew found: $(brew --version | head -1)${NC}"

# ---- 2. Python 3.12 -------------------------------------------------
step "Checking Python 3.12..."
if ! command -v python3.12 >/dev/null 2>&1; then
    echo -e "${YELLOW}  Installing python@3.12 via brew...${NC}"
    brew install python@3.12
fi
PY="$(command -v python3.12)"
echo -e "${GREEN}  found: $($PY --version) at $PY${NC}"

# ---- 3. Node LTS ---------------------------------------------------
step "Checking Node..."
if ! command -v node >/dev/null 2>&1; then
    echo -e "${YELLOW}  Installing node via brew...${NC}"
    brew install node
fi
echo -e "${GREEN}  found: Node $(node --version)${NC}"

# ---- 4. Backend venv + requirements + Nuitka ----------------------
step "Creating backend virtual environment..."
cd backend
if [ ! -d .venv ]; then
    "$PY" -m venv .venv
    echo -e "${GREEN}  Created backend/.venv${NC}"
else
    echo -e "${GREEN}  backend/.venv already exists${NC}"
fi

step "Installing backend Python dependencies..."
./.venv/bin/python -m pip install --upgrade pip setuptools wheel
./.venv/bin/python -m pip install -r requirements.txt

step "Installing Nuitka + Pillow + pywebview (build + runtime tooling)..."
./.venv/bin/python -m pip install nuitka ordered-set zstandard pillow pywebview

cd "$ROOT"

# On external volumes formatted as ExFAT/FAT, macOS writes "._file" companion
# metadata alongside every file. Nuitka chokes on them. Strip them here so
# the first build doesn't fail.
if [[ "$ROOT" == /Volumes/* ]]; then
    step "Stripping AppleDouble metadata from project tree..."
    find "$ROOT" -name '._*' -type f -delete 2>/dev/null || true
fi

# ---- 5. Frontend npm install ---------------------------------------
step "Installing frontend npm dependencies..."
cd frontend
npm install
cd "$ROOT"

# ---- 6. Done --------------------------------------------------------
cat <<EOF

${GREEN}================================================================${NC}
  Setup complete.
${GREEN}================================================================${NC}

  To build the distributable .app:
      ./scripts/build-macos.sh

  To run in dev mode from the venv (optional, for testing pre-build):
      ./backend/.venv/bin/python backend/launcher.py
      (frontend/dist must be built first: cd frontend && npm run build)

EOF
