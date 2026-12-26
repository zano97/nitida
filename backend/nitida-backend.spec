# PyInstaller spec — Nitida backend Tauri sidecar (ONE-DIR folder).
#
#   cd backend && python -m PyInstaller nitida-backend.spec
#   -> dist/nitida-backend/            (folder)
#        ├─ nitida-backend[.exe]       (the executable)
#        └─ _internal/                 (Python runtime + all libs/data)
#
# CI copies the whole dist/nitida-backend/ folder into the Tauri app as a
# `resources` bundle; the Rust side spawns Contents/Resources/nitida-backend/
# nitida-backend[.exe] directly (see src-tauri/src/lib.rs).
#
# Why one-dir (was one-file): a one-file build re-extracts the entire ~256 MB
# payload to a temp dir on EVERY launch, and macOS re-scans each freshly-written
# dylib — measured at ~123 s to first response. One-dir keeps the libs on disk
# permanently (scanned once at install), so startup drops to a few seconds.
#
# Note: scientific deps (numba/llvmlite/scipy/sklearn/umap) need their data and
# dynamic libs collected explicitly.
import os

from PyInstaller.utils.hooks import collect_all, collect_submodules

# The network with which the assistant understands a question (ai/chooser.py).
datas = [(os.path.join(SPECPATH, "ai", "chooser.npz"), "ai")]   # noqa: F821
binaries, hiddenimports = [], []

for pkg in (
    "numba", "llvmlite", "scipy", "sklearn", "umap", "pynndescent",
    "lmfit", "fastapi", "starlette", "uvicorn", "pydantic", "pydantic_core",
    # Vendor file-format readers (v2.1.0): h5py needs its libhdf5 dylibs
    # collected; the pure-Python readers ride along harmlessly and this also
    # covers any lazy imports PyInstaller's static analysis would miss.
    "h5py", "renishawWiRE", "brukeropus", "spc_io", "jcamp",
    # XLSX export (/viz/export-data): pandas only imports openpyxl lazily through
    # import_optional_dependency("openpyxl"), which static analysis cannot see —
    # without this the "All parameters" XLSX export is an HTTP 500 in the bundle.
    # (et_xmlfile is openpyxl's writer dependency.)
    "openpyxl", "et_xmlfile",
):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

hiddenimports += collect_submodules("uvicorn")
hiddenimports += [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
]

a = Analysis(
    ["sidecar.py"],
    pathex=[SPECPATH],            # noqa: F821 — injected by PyInstaller (= backend/)
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    # The sidecar is headless: drop the desktop-GUI stacks used by launcher.py
    # and license_tool, which the server never imports.
    excludes=["tkinter", "webview", "pywebview", "PyQt6", "PyQt5", "PySide6"],
    noarchive=False,
)

pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,        # one-dir: binaries/datas go into COLLECT below
    name="nitida-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="nitida-backend",        # -> dist/nitida-backend/ (folder)
)
