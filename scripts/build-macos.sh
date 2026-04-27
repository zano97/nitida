#!/usr/bin/env bash
# Spectra — macOS build script (PyInstaller)
#
# Usage:  ./scripts/build-macos.sh
# Output: dist/Spectra.app  and  dist/Spectra-<version>-macos.zip
#
# Prerequisite (install ONCE via the one-shot setup script):
#   ./scripts/setup-macos.sh
# That installs Homebrew/Python/Node and creates backend/.venv with
# all dependencies in an isolated environment. The build also needs
# PyInstaller:
#   backend/.venv/bin/pip install 'pyinstaller>=6.10' 'pyinstaller-hooks-contrib>=2024.9'
#
# We build with PyInstaller (not Nuitka) because numba's @njit JIT needs
# to introspect Python bytecode at runtime — which PyInstaller preserves
# (ships plain .pyc + the CPython interpreter) and Nuitka destroys (AOT
# compiles to C). Switching fixed UMAP/map-analysis slowness in bundles
# caused by @njit decorators silently degrading to no-ops.
#
# No Apple Developer certificate is required; the bundle is ad-hoc
# signed with JIT entitlements so the hardened runtime doesn't block
# numba/llvmlite's executable-memory allocations. On first open the
# customer may need to right-click → Open (or System Settings → Privacy
# → "Open anyway") once — standard unsigned-app UX on macOS.

set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
APP_NAME="Spectra"
VERSION="$(grep -oE '"version": "[^"]+"' frontend/package.json | head -1 | cut -d'"' -f4)"
DIST_DIR="$ROOT/dist"
ARTIFACT="$DIST_DIR/$APP_NAME-$VERSION-macos.zip"

# Build intermediates on a dedicated tmpdir. PyInstaller writes lots of
# small files during Analysis + COLLECT, and when $ROOT is on an external
# ExFAT volume the filesystem chokes on AppleDouble "._*" companions.
# Staying on internal APFS (via mktemp) keeps the build fast and clean.
WORK_DIR="$(mktemp -d -t spectra-pyi-work)"
trap 'rm -rf "$WORK_DIR"' EXIT

VENV_PY="$ROOT/backend/.venv/bin/python"
VENV_PYI="$ROOT/backend/.venv/bin/pyinstaller"
if [ ! -x "$VENV_PY" ]; then
  echo "backend/.venv not found — run ./scripts/setup-macos.sh first." >&2
  exit 1
fi
if [ ! -x "$VENV_PYI" ]; then
  echo "PyInstaller not installed in backend/.venv. Run:" >&2
  echo "  $VENV_PY -m pip install 'pyinstaller>=6.10' 'pyinstaller-hooks-contrib>=2024.9'" >&2
  exit 1
fi

echo "================================================================"
echo "  Spectra · macOS build (PyInstaller) · v$VERSION"
echo "================================================================"

# ---- 0. Clean AppleDouble metadata on external volumes -------------
# External SSDs formatted ExFAT/FAT32 auto-spawn "._file" metadata
# companions. PyInstaller's bootloader embedding step happily ignores
# them but `codesign --deep` stumbles on them later. Strip upfront.
if [[ "$ROOT" == /Volumes/* ]]; then
  echo "[0/5] Cleaning AppleDouble metadata (external volume detected)..."
  find "$ROOT" -name '._*' -type f -delete 2>/dev/null || true
fi

# ---- 1. Frontend production bundle ---------------------------------
echo "[1/5] Building frontend (Vite production)..."
( cd frontend && npm install --silent && npm run build )

# ---- 1b. Regenerate brand icon (.icns) -----------------------------
echo "[1b/5] Regenerating brand icon..."
"$VENV_PY" scripts/gen-icons.py
ICON="$ROOT/assets/Spectra.icns"
if [ ! -f "$ICON" ]; then
  echo "  WARN: $ICON not produced — building without custom icon" >&2
fi

# ---- 2. PyInstaller --onedir build ---------------------------------
echo "[2/5] Building with PyInstaller (~3-5 min)..."
rm -rf "$DIST_DIR"
mkdir -p "$DIST_DIR"

"$VENV_PYI" \
  --clean --noconfirm \
  --distpath "$DIST_DIR" \
  --workpath "$WORK_DIR" \
  "$ROOT/build/spectra.spec"

APP_PATH="$DIST_DIR/$APP_NAME.app"
if [ ! -d "$APP_PATH" ]; then
  echo "ERROR: expected $APP_PATH but it's missing" >&2
  exit 1
fi

# ---- 3. Pre-warm numba JIT cache -----------------------------------
# Run UMAP once against a tiny dataset so numba compiles + caches the
# ~50 @njit(parallel=True, cache=True) functions that pynndescent and
# umap.layouts rely on. The resulting .nbc/.nbi go inside the bundle
# at Contents/Resources/numba-cache-prebuilt/. On first launch the
# backend's _setup_numba_cache() copies them into the per-user cache
# directory so the customer's FIRST UMAP is already fast — no 30-60s
# cold-compile wait.
#
# The cache is specific to Python + numba + llvmlite versions AND the
# build machine's CPU features. Fine for us because we ship per-arch
# (arm64) and both build + users are on Apple Silicon.
echo "[3/5] Pre-warming numba JIT cache..."
CACHE_PREWARMED="$WORK_DIR/numba-cache-prebuilt"
rm -rf "$CACHE_PREWARMED"
if "$VENV_PY" "$ROOT/scripts/prewarm-numba-cache.py" "$CACHE_PREWARMED"; then
  RESOURCES_DIR="$APP_PATH/Contents/Resources"
  mkdir -p "$RESOURCES_DIR"
  rm -rf "$RESOURCES_DIR/numba-cache-prebuilt"
  ditto "$CACHE_PREWARMED" "$RESOURCES_DIR/numba-cache-prebuilt"
  NBC_COUNT=$(find "$RESOURCES_DIR/numba-cache-prebuilt" -name '*.nbc' 2>/dev/null | wc -l | tr -d ' ')
  echo "  [ok] prewarmed cache shipped ($NBC_COUNT .nbc files)"
else
  echo "  WARN: prewarm failed — first UMAP run will be slow for users." >&2
fi

# ---- 4. Codesign (ad-hoc) with JIT entitlements --------------------
# macOS 26 (Tahoe) is strict on two axes:
#   (a) SIGKILLs any process that dlopen()s an unsigned .so — kernel
#       logs "Invalid Page" in CODESIGNING and the app dies during
#       numba's dlopen of its threading backend.
#   (b) Even when signed, JIT compilers (numba/llvmlite) can't allocate
#       executable memory without explicit entitlements. Without them,
#       @njit(parallel=True) silently falls back to serial execution.
#
# We sign ad-hoc (no Apple Developer cert required) AND pass the
# entitlements plist that unlocks JIT. `--deep` signs every nested
# .so/.dylib recursively. `--options runtime` enables the hardened
# runtime — required for entitlements to actually apply.
echo "[4/5] Codesigning with JIT entitlements..."
find "$APP_PATH" -name '._*' -type f -delete 2>/dev/null || true
xattr -cr "$APP_PATH" 2>/dev/null || true

ENTITLEMENTS="$ROOT/scripts/entitlements.plist"
codesign --force --deep --sign - --options runtime \
  --entitlements "$ENTITLEMENTS" \
  "$APP_PATH" 2>&1 | tail -5 || true

if codesign --verify --verbose=0 "$APP_PATH" 2>/dev/null; then
  echo "  [ok] bundle signed and verified"
  if codesign -d --entitlements - "$APP_PATH" 2>&1 | grep -q allow-jit; then
    echo "  [ok] JIT entitlements embedded"
  else
    echo "  WARN: JIT entitlements missing — UMAP parallelism will fail" >&2
  fi
else
  echo "  WARN: codesign verification failed — app may SIGKILL on first dlopen" >&2
fi

# ---- 5. Zip for distribution ---------------------------------------
echo "[5/5] Creating zip for distribution..."
find "$DIST_DIR" -name '._*' -type f -delete 2>/dev/null || true
( cd "$DIST_DIR" && zip -qry "$ARTIFACT" "$APP_NAME.app" )

BYTES=$(stat -f%z "$ARTIFACT")
MB=$(( BYTES / 1024 / 1024 ))

cat <<EOF

================================================================
  Done.
  Artifact: $ARTIFACT  (${MB} MB)

  To test locally:
      open "$APP_PATH"

  To distribute: send the zip. Customer extracts and drags
  Spectra.app to /Applications. On first launch:
      1. Double-click — macOS may block (ad-hoc signed, no Dev ID).
      2. System Settings → Privacy & Security → "Open anyway"
      Or from Terminal:  xattr -cr /Applications/Spectra.app
================================================================
EOF
