# PyInstaller spec — Nitida backend Tauri sidecar (single-file executable).
#
#   cd backend && python -m PyInstaller nitida-backend.spec
#   -> dist/nitida-backend[.exe]
#
# CI (Block C) renames it to the Tauri sidecar convention and drops it in
#   frontend/src-tauri/binaries/nitida-backend-<target-triple>[.exe]
#
# Note: scientific deps (numba/llvmlite/scipy/sklearn/umap) need their data and
# dynamic libs collected explicitly. One-file keeps it a single externalBin; if
# first-launch unpack proves slow we can switch to one-dir + Tauri `resources`.
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas, binaries, hiddenimports = [], [], []

for pkg in (
    "numba", "llvmlite", "scipy", "sklearn", "umap", "pynndescent",
    "lmfit", "fastapi", "starlette", "uvicorn", "pydantic", "pydantic_core",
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
    a.binaries,
    a.datas,
    [],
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
