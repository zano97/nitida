#!/usr/bin/env bash
# Nitida launcher — starts both backend and frontend with a single command.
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
echo "║                    Nitida                     ║"
echo "║   FastAPI backend + React frontend launcher   ║"
echo "╚═══════════════════════════════════════════════╝"
echo -e "${NC}"

# --- Find Python 3.12, 3.13 or 3.14: some libraries have no package for the others ---
PYTHON=""
for candidate in python3.12 python3.13 python3.14 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    version=$("$candidate" -c "import sys; print(sys.version_info.major, sys.version_info.minor)" 2>/dev/null || echo "")
    if [ -n "$version" ]; then
      major=$(echo "$version" | cut -d' ' -f1)
      minor=$(echo "$version" | cut -d' ' -f2)
      if [ "$major" -eq 3 ] && [ "$minor" -ge 12 ] && [ "$minor" -le 14 ]; then
        PYTHON="$candidate"
        break
      fi
    fi
  fi
done

if [ -z "$PYTHON" ]; then
  echo -e "${RED}✗ Python 3.12, 3.13 or 3.14 not found. Please install one of them.${NC}"
  exit 1
fi
echo -e "${GREEN}✓ Using $($PYTHON --version)${NC}"

# --- Is something else on the port? The page would talk to the engine of the installed app ---
if [ "$FRONTEND_ONLY" -eq 0 ] \
  && "$PYTHON" -c "import socket, sys; sys.exit(socket.socket().connect_ex(('127.0.0.1', 8000)) != 0)"; then
  echo -e "${RED}✗ Port 8000 is in use. Close Nitida, or whatever uses it, and start again.${NC}"
  exit 1
fi

# --- Venv setup ---
if [ "$SKIP_INSTALL" -eq 0 ] && [ "$FRONTEND_ONLY" -eq 0 ]; then
  if [ ! -f .venv/bin/activate ]; then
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
  # Up to five seconds to finish
  for _ in $(seq 1 20); do
    kill -0 "${PIDS[@]}" 2>/dev/null || break
    sleep 0.25
  done
  for pid in "${PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null || true
    fi
  done
  echo -e "${GREEN}Done. ${NC}"
}
trap cleanup EXIT
trap exit INT TERM

# --- Start backend ---
if [ "$FRONTEND_ONLY" -eq 0 ]; then
  echo -e "${BLUE}→ Starting backend on http://localhost:8000${NC}"
  # shellcheck disable=SC1091
  source .venv/bin/activate
  # "exec", so that the number kept for the end is the one of the engine itself
  (
    cd backend && \
    exec python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000 \
      > >(sed $'s/^/\033[0;34m[backend]\033[0m /') 2>&1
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
    cd frontend && \
    exec node node_modules/vite/bin/vite.js \
      > >(sed $'s/^/\033[0;35m[frontend]\033[0m /') 2>&1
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
