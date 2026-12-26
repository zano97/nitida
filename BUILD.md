# Building Nitida for distribution

This document is the **internal build guide** (vendor-side). It is not
shipped to end users.

> **What customers install is built by GitHub** (`.github/workflows/release.yml`,
> started by a version tag; see `DISTRIBUTION.md`). Of this document only
> **"Windows installer hooks"** and **"Versioning"** are about it. The rest
> describes the older Nuitka zip, which opens the browser.

Nitida compiles to a **self-contained** native binary with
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

- `dist/Nitida.app` — the bundle, drag-and-drop into `/Applications`
- `dist/Nitida-<version>-macos.zip` — what you send to customers
- Total size: ~180–220 MB (uvicorn + scipy + numpy + React are big)

### What the customer does

1. Download the zip, unzip it, drag `Nitida.app` to `/Applications`
2. Double-click → macOS says `"Nitida" is damaged and can't be opened`
3. **System Settings → Privacy & Security** → scroll to **Security** →
   click **Open Anyway** next to the Nitida entry → re-open

Alternative for technical customers, one Terminal command:
```
xattr -cr /Applications/Nitida.app && open /Applications/Nitida.app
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

- `dist\Nitida\Nitida.exe` — the executable, together with ~200 DLL/PYD
  files it depends on. Do not separate them.
- `dist\Nitida-<version>-windows.zip` — what you send to customers

### What the customer does

1. Download the zip, extract to e.g. `C:\Program Files\Nitida\`
2. Double-click `Nitida.exe` → SmartScreen says
   `"Windows protected your PC"` → click **More info** → **Run anyway**
3. From then on, Nitida launches normally

Buying an **EV Code Signing certificate** (~$300/year) removes the
SmartScreen warning. Not recommended for the first release.

---

## Windows installer hooks (Tauri/NSIS) — `frontend/src-tauri/installer-hooks.nsh`

> This is about the **shipped** Windows installer (`Nitida_<ver>_x64-setup.exe`,
> built by `tauri-action` in `.github/workflows/release.yml`), not the legacy
> Nuitka zip above. See `DISTRIBUTION.md` for the release flow.

**Why the file exists.** Tauri generates its own `installer.nsi` from a
template and lets us splice macros into it via
`bundle.windows.nsis.installerHooks`. We use two:

| Hook | What ours does |
|---|---|
| `NSIS_HOOK_PREINSTALL` | closes the GUI exe, kills every `nitida-backend.exe`, then deletes the folder of the old engine |
| `NSIS_HOOK_PREUNINSTALL` | the same, before the uninstaller starts deleting |

The sidecar is the point. `tauri-plugin-updater` ends `install_inner()` with
`std::process::exit(0)`, so `RunEvent::Exit` never fires and `lib.rs` never
calls `stop_backend()`. `nitida-backend.exe` outlives the app, keeps
`$INSTDIR\nitida-backend\*.dll` open, and the next installer's `File`
instructions cannot overwrite them — the install section aborts and the machine
collects one more orphan per attempt (that is the 2.1.4 Windows bug). Tauri's
stock template already closes the GUI exe for us
(`!insertmacro CheckIfAppIsRunning` right after the hook) but knows nothing
about the sidecar. Note the GUI exe is **`nitida.exe`**, lowercase: Tauri's
`${MAINBINARYNAME}` is the *cargo crate name* (`Cargo.toml` → `name = "nitida"`),
`tauri.conf.json` sets no `mainBinaryName`, and v2 no longer renames the binary
to `productName`. The hooks use `${MAINBINARYNAME}.exe` rather than spelling it
out — a hardcoded `Nitida.exe` would only match because `nsis_tauri_utils`
lowercases both sides. The same file also drops an Add/Remove-Programs entry whose
`uninstall.exe` no longer exists, which is what causes "Already Installed" with
no way forward after someone deletes `%LOCALAPPDATA%\Nitida` by hand.

**Re-check this file on every Tauri upgrade.** It is written against the
`installer.nsi` template shipped with `@tauri-apps/cli` 2.11.3 and depends on
three things that template could change: the hook insertion points, the
`nsis_tauri_utils` plugin being `!addplugindir`'d before them, and MUI2's
`MUI_CUSTOMFUNCTION_GUIINIT` being free for us to define. The file carries a
line-numbered map of where it lands, plus `!error` guards that fail the build
loudly if `MAINBINARYNAME` is out of scope at expansion time or if `UNINSTKEY`
stops matching the registry path the stale-key cleanup hardcodes. Diff
the new template (`tauri-apps/tauri`, `crates/tauri-bundler/src/windows/nsis/
installer.nsi`) against the map in the header before shipping an upgrade.

**Verifying it compiled and ran.** Run the preprocessor locally — this is the
real gate, and it is fast:

```bash
brew install makensis          # or: apt-get install nsis
scripts/check-installer-hooks.sh
```

It feeds the hooks file to `makensis -PPO` inside a harness that reproduces the
defines Tauri has in scope at the insertion points, with `nsis_tauri_utils`
stubbed (that plugin is a Windows DLL). It asserts the file is included, that
**both** hook macros expand with `MAINBINARYNAME=nitida` (lowercase — a capital
`N` would mean someone set `mainBinaryName` or renamed the crate, and the hooks
would be killing a process that no longer exists), that the kills land in the
installer *and* the uninstaller, and that the stale-key cleanup is reached from
`.onGUIInit`. It also fails if the file stops being pure ASCII: NSIS reads a
BOM-less include in the platform code page, so a stray em dash aborts the
compile on one OS and is silent mojibake on another.

The two failures it catches that nothing else does: a macro renamed so Tauri's
`!ifmacrodef` no longer matches — which expands to **nothing**, silently, with a
perfectly green Windows build — and a guard that never fires because the macro
was never expanded.

**What the Windows CI job can and cannot tell you.** `tauri-bundler` prints
*none* of makensis's output: the log jumps straight from
`Running makensis to produce …_x64-setup.exe` to the next bundler step, minutes
later. The `[nitida-hooks]` `!warning` markers are therefore **invisible in CI** —
do not look for them there (an earlier version of this document said to; it was
wrong). What the job does prove is that makensis accepted the script, because a
syntax error or an `!error` guard aborts the bundle: if the log later lists
`bundle\nsis\Nitida_<version>_x64-setup.exe`, the hooks compiled. That is the
**version from `tauri.conf.json`, not the tag** — tag `v2.1.5-test` still
produces `Nitida_2.1.5_x64-setup.exe`.

Raising the verbosity does not help enough to be worth it: `--verbose` on the
tauri-action `args` maps to `-V4`, which adds a line per `File` — about 600 of
them for the one-dir sidecar.

`matrix.fail-fast` is `false`, so **a broken NSIS build does not fail the run** —
macOS and Linux still upload and the release just quietly has no Windows
assets. Always check the job, not only the release page.

**The static check** (`cd frontend && npx vitest run src/lib/installerHooks.test.ts`)
runs everywhere, with no NSIS installed. It verifies the hook is registered, the
file exists, both macros are defined, both process names are killed, the GUI exe
is never hardcoded, the remaining hardcoded names still match
`tauri.conf.json`, the registry delete is guarded and HKCU-only, and the
block/label/`StrCpy` structure is sane. It is not a compiler.

**Before you tag, check the hook file is actually committed.** It is a new,
untracked file and `git commit -am …` stages only *tracked* ones, so it is easy
to tag a commit whose `tauri.conf.json` names a hook file that is not in the
tree. Tauri then dies in `dunce::canonicalize` before `makensis` starts, and
because `matrix.fail-fast` is `false` the release publishes with macOS/Linux
assets and **no Windows setup.exe** — strictly worse than 2.1.4. The gate:

```bash
git ls-files --error-unmatch \
  frontend/src-tauri/installer-hooks.nsh \
  frontend/src/lib/installerHooks.test.ts
```

Non-zero exit means the file is untracked — `git add` it before tagging.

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

- **macOS**: `open /Applications/Nitida.app --stdout /tmp/nitida.log 2>&1`
- **Windows**: run `Nitida.exe` from a `cmd.exe` window to see output.

---

## Troubleshooting the build

| Symptom | Likely cause |
|---|---|
| `Nuitka complains about missing module` | add `--include-package=<missing>` to the script |
| Bundle starts but UI is blank | `frontend/dist` was not rebuilt — `cd frontend && npm run build` |
| Browser opens to `localhost:8765` but nothing loads | port 8765 is used by another app; launcher should auto-fall-back, check logs |
| macOS: `"Nitida" is damaged` even after Open Anyway | quarantine xattr survived; run `xattr -cr Nitida.app` |
| macOS: Nuitka crashes with `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xb0` | External SSD (ExFAT/FAT) wrote AppleDouble `._*` metadata; build script now auto-cleans them, or run `find . -name '._*' -delete` manually |
| Windows: `VCRUNTIME140.dll missing` on customer PC | install `Microsoft Visual C++ Redistributable` (should be bundled by Nuitka, but some Win10 editions are bare) |

---

## Versioning

The updater goes by the version in `frontend/src-tauri/tauri.conf.json`, and
everything else must say the same: `frontend/package.json`,
`frontend/package-lock.json` (twice), `frontend/src-tauri/Cargo.toml`,
`frontend/src-tauri/Cargo.lock` (package `nitida`) and `VERSION` in
`backend/main.py`. `tests/test_smoke.py` compares them; the page reads its own
from `package.json`.

```bash
# 1. change the version in those places, run the tests, commit
cd backend && python -m pytest tests -q && cd ../frontend && npx vitest run && npm run lint

# 2. a draft of all the installers, to be tried and then deleted
git tag v2.2.0-test && git push origin v2.2.0-test

# 3. the release: published, mirrored to the public repository, offered by the updater
git tag v2.2.0 && git push origin v2.2.0
```

`release.yml` tries what it has built, and publishes nothing when that fails:
`scripts/try_engine.py` uses every part of the packaged engine on the three
systems, and `scripts/try_app.py` installs the new version over the published
one while that is open, uses it and removes it, on Windows and on two versions
of Ubuntu. The pictures kept with the run show what was on the screen. Nothing
opens the app on macOS: do that with the draft.

The Linux package needs Ubuntu 24.04, Debian 13 or newer. A program may not
start on a Linux older than the one that built it, so `release.yml` names that
machine instead of taking the latest. On macOS, numpy and scipy use Apple's
Accelerate in the form that came with macOS 13.3 (`minimumSystemVersion` in
`tauri.conf.json`).
