# Building Spectra for distribution

This document is the **internal build guide** (vendor-side). It is not
shipped to end users.

Spectra compiles to a **self-contained** native binary with
[Nuitka](https://nuitka.net). Customers do not need Python, Node, or any
dependency installed — they just double-click the `.app` / `.exe` and the
bundled runtime takes over.

The backend + compiled frontend are packaged together; the launcher
([`backend/launcher.py`](backend/launcher.py)) picks a free local port,
starts uvicorn, and opens the system browser on `http://127.0.0.1:<port>`.

---

## Pre-flight (once per product lifetime)

- [ ] Rotate keypair for production: `cd license_tool && python setup_keys.py --force`
- [ ] Copy the printed public key into [`backend/licensing/public_key.py`](backend/licensing/public_key.py)
- [ ] Back up `license_tool/keys/private.pem` offline (USB + password manager)

---

## macOS build (your main workstation)

### One-time setup — single command

```bash
./scripts/setup-macos.sh
```

This installs Homebrew-managed Python 3.12 and Node if missing, creates
`backend/.venv`, installs the backend requirements, Nuitka, and runs
`npm install` in `frontend/`. It uses its own venv so the build is not
influenced by your personal Python setup (e.g. miniconda).

You only run this script **once per machine** (and again if you pull new
code that changes dependencies — it's idempotent).

### Build

```bash
./scripts/build-macos.sh
```

Takes ~10 minutes the first time, ~3 minutes on subsequent builds (Nuitka
caches compiled modules in `~/.cache/Nuitka`).

### Output

- `dist/Spectra.app` — the bundle, drag-and-drop into `/Applications`
- `dist/Spectra-<version>-macos.zip` — what you send to customers
- Total size: ~180–220 MB (uvicorn + scipy + numpy + React are big)

### What the customer does

1. Download the zip, unzip it, drag `Spectra.app` to `/Applications`
2. Double-click → macOS says `"Spectra" is damaged and can't be opened`
3. **System Settings → Privacy & Security** → scroll to **Security** →
   click **Open Anyway** next to the Spectra entry → re-open

Alternative for technical customers, one Terminal command:
```
xattr -cr /Applications/Spectra.app && open /Applications/Spectra.app
```

Buying an **Apple Developer ID certificate** (€99/year) + notarization
removes this warning entirely. See `README.md > Distribution` if/when
you decide to invest.

---

## Windows build (separate Windows machine or VM)

### One-time setup — single command

Open PowerShell in the repo root and run:

```powershell
.\scripts\setup-windows.ps1
```

This installs everything from scratch: Python 3.12, Node.js LTS (via winget),
creates `backend\.venv`, installs the backend requirements, Nuitka, and runs
`npm install` in `frontend\`. If winget itself is missing, install "App
Installer" from the Microsoft Store and re-run.

You only run this script **once per machine**. If later you pull new code that
changes dependencies, re-run it (it's idempotent — existing installs are
skipped).

### Build

```powershell
.\scripts\build-windows.ps1
```

### Output

- `dist\Spectra\Spectra.exe` — the executable, together with ~200 DLL/PYD
  files it depends on. Do not separate them.
- `dist\Spectra-<version>-windows.zip` — what you send to customers

### What the customer does

1. Download the zip, extract to e.g. `C:\Program Files\Spectra\`
2. Double-click `Spectra.exe` → SmartScreen says
   `"Windows protected your PC"` → click **More info** → **Run anyway**
3. From then on, Spectra launches normally

Buying an **EV Code Signing certificate** (~$300/year) removes the
SmartScreen warning. Not recommended for the first release.

---

## Linux build (deferred)

When we get to it: create `scripts/build-linux.sh` that produces an
**AppImage** (single executable) or a `.tar.gz`. Nuitka flags are
identical to macOS minus the `--macos-*` ones.

---

## Smoke test the binary locally

Before sending a build to a customer, test on a clean account (create a
second macOS user or a spare Windows account) without Python installed:

1. Extract the zip, launch.
2. Confirm the ActivationScreen appears with a fresh fingerprint.
3. Generate a license with `license_tool/main.py` → install → app unlocks.
4. Open **Settings → License** → click Deactivate → confirm app returns
   to ActivationScreen.

If any step fails, inspect the launcher logs:

- **macOS**: `open /Applications/Spectra.app --stdout /tmp/spectra.log 2>&1`
- **Windows**: run `Spectra.exe` from a `cmd.exe` window to see output.

---

## Troubleshooting the build

| Symptom | Likely cause |
|---|---|
| `Nuitka complains about missing module` | add `--include-package=<missing>` to the script |
| Bundle starts but UI is blank | `frontend/dist` was not rebuilt — `cd frontend && npm run build` |
| Browser opens to `localhost:8765` but nothing loads | port 8765 is used by another app; launcher should auto-fall-back, check logs |
| macOS: `"Spectra" is damaged` even after Open Anyway | quarantine xattr survived; run `xattr -cr Spectra.app` |
| macOS: Nuitka crashes with `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xb0` | External SSD (ExFAT/FAT) wrote AppleDouble `._*` metadata; build script now auto-cleans them, or run `find . -name '._*' -delete` manually |
| Windows: `VCRUNTIME140.dll missing` on customer PC | install `Microsoft Visual C++ Redistributable` (should be bundled by Nuitka, but some Win10 editions are bare) |

---

## Versioning

Bump `VITE_APP_VERSION` in `frontend/.env.production` (and `.env.development`
if you want dev to reflect the same) **before** building. The build script
reads the `version` field in `frontend/package.json` for the zip filename.

Release workflow:

```bash
# 1. bump version in package.json + env files
# 2. commit + tag
git commit -am "Release v2.1.0"
git tag v2.1.0

# 3. build on macOS
./scripts/build-macos.sh

# 4. push tag + build on Windows machine
git push origin v2.1.0
# (on Windows: pull, then .\scripts\build-windows.ps1)

# 5. upload both zips to your distribution channel
```
