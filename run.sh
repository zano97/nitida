#!/usr/bin/env bash
# RamanLab Pro launcher — starts both backend and frontend with a single command.
#
# Usage:
#   ./run.sh                   start everything, open browser
#   ./run.sh --no-install      skip dependency checks
#   ./run.sh --no-browser      don't open the browser
#   ./run.sh --backend-only    only start the FastAPI backend
#   ./run.sh --frontend-only   only start the Vite frontend

set -e

# Resolve script directory so we can be invoked from anywhere
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# --- Parse flags ---
SKIP_INSTALL=0
NO_BROWSER=0
BACKEND_ONLY=0
FRONTEND_ONLY=0

while [[ $# -gt 0 ]]; do
  case $1 in
    --no-install) SKIP_INSTALL=1; shift ;;
    --no-browser) NO_BROWSER=1; shift ;;
    --backend-only) BACKEND_ONLY=1; shift ;;
    --frontend-only) FRONTEND_ONLY=1; shift ;;
    -h|--help)
      sed -n '2,10p' "$0" | sed 's/^# *//'
      exit 0
      ;;
    *)
      echo "Unknown flag: $1" >&2
      exit 1
      ;;
  esac
done

# --- Colors for pretty output ---
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${BLUE}"
echo "╔═══════════════════════════════════════════════╗"
echo "║          RamanLab Pro  —  v2.0.0              ║"
echo "║   FastAPI backend + React frontend launcher   ║"
echo "╚═══════════════════════════════════════════════╝"
echo -e "${NC}"

# --- Find a Python 3.10+ interpreter ---
PYTHON=""
for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    version=$("$candidate" -c "import sys; print(sys.version_info.major, sys.version_info.minor)" 2>/dev/null || echo "")
    if [ -n "$version" ]; then
      major=$(echo "$version" | cut -d' ' -f1)
      minor=$(echo "$version" | cut -d' ' -f2)
      if [ "$major" -ge 3 ] && [ "$minor" -ge 10 ]; then
        PYTHON="$candidate"
        break
      fi
    fi
  fi
done

if [ -z "$PYTHON" ]; then
  echo -e "${RED}✗ Python 3.10+ not found. Please install Python 3.10 or newer.${NC}"
  exit 1
fi
echo -e "${GREEN}✓ Using $($PYTHON --version)${NC}"

# --- Venv setup ---
if [ "$SKIP_INSTALL" -eq 0 ] && [ "$FRONTEND_ONLY" -eq 0 ]; then
  if [ ! -d .venv ]; then
    echo -e "${YELLOW}Creating virtual environment…${NC}"
    "$PYTHON" -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate

  if [ ! -f .venv/.installed ] || [ backend/requirements.txt -nt .venv/.installed ]; then
    echo -e "${YELLOW}Installing backend dependencies…${NC}"
    pip install -q --upgrade pip
    pip install -q -r backend/requirements.txt
    touch .venv/.installed
  else
    echo -e "${GREEN}✓ Backend dependencies up to date${NC}"
  fi
fi

# --- Check Ollama (optional, for AI features) ---
if [ "$FRONTEND_ONLY" -eq 0 ]; then
  if command -v ollama >/dev/null 2>&1; then
    echo -e "${GREEN}✓ Ollama found${NC}"

    # Optimal Ollama settings for RamanLab
    # OLLAMA_NUM_PARALLEL: allow only 1 parallel request (saves memory)
    # OLLAMA_MAX_LOADED_MODELS: keep only 1 model in memory at a time
    # OLLAMA_KEEP_ALIVE: -1 = keep model loaded until explicitly unloaded (via the Unload button in the UI)
    # OLLAMA_FLASH_ATTENTION: enable flash attention for faster inference
    export OLLAMA_NUM_PARALLEL=1
    export OLLAMA_MAX_LOADED_MODELS=1
    export OLLAMA_KEEP_ALIVE="-1"
    export OLLAMA_FLASH_ATTENTION=1

    # Check if ollama server is already running
    if curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
      echo -e "${GREEN}✓ Ollama server running${NC}"
    else
      echo -e "${YELLOW}→ Starting Ollama server...${NC}"
      # Start ollama serve in background with optimised settings
      OLLAMA_NUM_PARALLEL=$OLLAMA_NUM_PARALLEL \
      OLLAMA_MAX_LOADED_MODELS=$OLLAMA_MAX_LOADED_MODELS \
      OLLAMA_KEEP_ALIVE=$OLLAMA_KEEP_ALIVE \
      OLLAMA_FLASH_ATTENTION=$OLLAMA_FLASH_ATTENTION \
      ollama serve &>/dev/null &
      OLLAMA_PID=$!
      PIDS+=($OLLAMA_PID)
      # Wait for Ollama to be ready (up to 15 seconds)
      OLLAMA_READY=0
      for _ in $(seq 1 15); do
        if curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
          echo -e "${GREEN}✓ Ollama server ready${NC}"
          OLLAMA_READY=1
          break
        fi
        sleep 1
      done
      if [ "$OLLAMA_READY" -eq 0 ]; then
        echo -e "${YELLOW}⚠ Ollama server failed to start. AI features will be unavailable.${NC}"
      fi
    fi
  else
    echo -e "${YELLOW}⚠ Ollama not found. AI features require Ollama.${NC}"
    echo -e "${YELLOW}  Install from: https://ollama.com${NC}"
    echo -e "${YELLOW}    macOS:   brew install ollama${NC}"
    echo -e "${YELLOW}    Linux:   curl -fsSL https://ollama.com/install.sh | sh${NC}"
    echo -e "${YELLOW}    Windows: Download from https://ollama.com/download${NC}"
  fi
fi

# --- Frontend deps ---
if [ "$SKIP_INSTALL" -eq 0 ] && [ "$BACKEND_ONLY" -eq 0 ]; then
  if [ ! -d frontend/node_modules ]; then
    echo -e "${YELLOW}Installing frontend dependencies (npm install)…${NC}"
    (cd frontend && npm install --silent)
  else
    echo -e "${GREEN}✓ Frontend dependencies up to date${NC}"
  fi
fi

# --- Cleanup on exit ---
PIDS=()
cleanup() {
  echo ""
  echo -e "${YELLOW}Shutting down…${NC}"
  for pid in "${PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  # Small grace period
  sleep 0.5
  for pid in "${PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null || true
    fi
  done
  echo -e "${GREEN}Done. ${NC}"
}
trap cleanup INT TERM EXIT

# --- Start backend ---
if [ "$FRONTEND_ONLY" -eq 0 ]; then
  echo -e "${BLUE}→ Starting backend on http://localhost:8000${NC}"
  # shellcheck disable=SC1091
  source .venv/bin/activate
  (
    cd backend && \
    python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000 2>&1 \
      | sed $'s/^/\033[0;34m[backend]\033[0m /'
  ) &
  PIDS+=($!)

  # Wait for health check
  for _ in $(seq 1 40); do
    if curl -sf http://localhost:8000/api/health >/dev/null 2>&1; then
      echo -e "${GREEN}✓ Backend ready${NC}"
      break
    fi
    sleep 0.5
  done
fi

# --- Start frontend ---
if [ "$BACKEND_ONLY" -eq 0 ]; then
  echo -e "${BLUE}→ Starting frontend on http://localhost:5173${NC}"
  (
    cd frontend && npm run dev 2>&1 \
      | sed $'s/^/\033[0;35m[frontend]\033[0m /'
  ) &
  PIDS+=($!)

  # Give Vite a moment to start
  sleep 2
fi

# --- Open browser ---
if [ "$NO_BROWSER" -eq 0 ] && [ "$BACKEND_ONLY" -eq 0 ]; then
  sleep 1
  URL="http://localhost:5173"
  if command -v open >/dev/null 2>&1; then
    open "$URL" 2>/dev/null || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" 2>/dev/null || true
  fi
fi

echo ""
echo -e "${GREEN}╔═══════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║  Backend:  http://localhost:8000              ║${NC}"
echo -e "${GREEN}║  Docs:     http://localhost:8000/docs         ║${NC}"
echo -e "${GREEN}║  Frontend: http://localhost:5173              ║${NC}"
echo -e "${GREEN}║                                               ║${NC}"
echo -e "${GREEN}║  Press Ctrl+C to stop                         ║${NC}"
echo -e "${GREEN}╚═══════════════════════════════════════════════╝${NC}"

wait
