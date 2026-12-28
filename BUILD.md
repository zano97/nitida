# Building Nitida

To only use Nitida, take an [installer](https://github.com/zano97/nitida-releases/releases/latest), or start it from the
source code with `./run.sh` ([README](README.md#run-it-from-the-source-code)). This page is for the desktop app.

The installers that people download are built by GitHub Actions: see [`DISTRIBUTION.md`](DISTRIBUTION.md).

## The desktop app on your own computer

The app is a window (Tauri, Rust) that starts the engine (Python) and shows the page (React). You need Python 3.12,
Node.js 20 or newer, and Rust with the [system libraries of Tauri](https://tauri.app/start/prerequisites/). The commands
are for macOS and Linux.

```bash
# 1. The engine, packed into a folder. Do it again when something in backend/ changes
cd backend
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt "pyinstaller>=6.10" "pyinstaller-hooks-contrib>=2024.9"
python -m PyInstaller --clean --noconfirm nitida-backend.spec
rm -rf ../frontend/src-tauri/nitida-backend
cp -R dist/nitida-backend ../frontend/src-tauri/nitida-backend

# 2. The app
cd ../frontend
npm ci
npm run tauri:dev                                                                   # start it, or
npm run tauri:build -- --config '{"bundle":{"createUpdaterArtifacts":false}}'       # build the installers
```

The installers are then in `frontend/src-tauri/target/release/bundle/`. The option leaves out the files for the updater:
they have to be signed with the private key of Nitida, which is not in this repository.

In the main folder, with the same `.venv`, `python scripts/try_engine.py backend/dist/nitida-backend` tries every part of
the packed engine.

On an external disk (exFAT) macOS writes a `._…` file next to every file, and one in `frontend/src-tauri/capabilities/`
stops the build. Delete them first: `find frontend/src-tauri -name '._*' -delete`.

An installer built like this asks for a license key, as the published ones do. Without the line
`VITE_POLAR_ORGANIZATION_ID` in `frontend/.env.production` it does not.

## A version of your own

You may change Nitida and publish the result under the same license. Change these too, so that nobody takes your version
for the original, and the two can live on one computer:

| What | Where |
|---|---|
| Name and logo | In `frontend/src-tauri/tauri.conf.json`: `productName`, `identifier`, `longDescription` and the `title` of the window. The icons of the app: `npm run tauri icon <your logo>.png` in `frontend/`. The texts, also in the exported tables: `git grep -w Nitida frontend backend`. The logo in the pages: `frontend/src/components/brand/Logo.tsx` and `frontend/public/favicon.svg` |
| Copyright | Leave `© 2026 Michele Zanotti` where it stands (`copyright` in `tauri.conf.json`, *Settings → About*, the start page, `README.md`) and add your own name. Say there too that yours is a changed version, and since when: the license wants both (sections 4 and 5) |
| Name of the program file | Add `"mainBinaryName": "your-name"` to `tauri.conf.json`. Without it the file is called `nitida`, whatever `productName` says: Ubuntu does not install your version next to the original, and the Windows installer of each closes the other |
| Name of the engine | `git grep nitida-backend`, and `"app": "Nitida"` in `backend/main.py` and in `probe_port` of `frontend/src-tauri/src/lib.rs`. Without it your version and the original end each other's engine, and one goes on with the saved analyses of the other. Both use port 8000: only one can be open at a time, and the second one says so |
| Windows installer | `NITIDA_PRODUCTNAME` in `frontend/src-tauri/installer-hooks.nsh` and `PRODUCTNAME` in `scripts/check-installer-hooks.sh`: the same as `productName`. Otherwise the installer is not built |
| Folder of the saved analyses | `one.nitida` in `backend/services/workspaces.py`: the same as your `identifier`, because the uninstaller of Windows deletes the folder with that name when somebody asks for it |
| Updates | `plugins.updater` in `tauri.conf.json`: your address and your public key (`npx tauri signer generate` in `frontend/`). With the ones of Nitida your app offers the original as its update. Without updates of your own write `"endpoints": []` and leave the rest: without the block the app does not start |
| License key | The `VITE_POLAR_…` lines in `frontend/.env.production`: take them out, together with the last test in `frontend/src/api/license.test.ts`. Or put in your own, and in `FREE_LICENSE_URL` in `frontend/src/api/license.ts` the page where people get a key |
| Support address | `git grep support.nitida@gmail.com` |
| Link to the source code | `git grep github.com/zano97/nitida`. The license wants it to lead to the source code of *your* version |
| Releases | If you build with `.github/workflows/release.yml`: in it `zano97/nitida-releases` and the step that looks for the id of the license key, and your own [secrets](DISTRIBUTION.md#settings-and-secrets) |

The tests and `scripts/try_app.py` hold some of these names too: change them along.

## Windows installer hooks

> This is about `frontend/src-tauri/installer-hooks.nsh`, which goes into
> `Nitida_<ver>_x64-setup.exe`. `tauri-action` builds that in
> `.github/workflows/release.yml`. See [`DISTRIBUTION.md`](DISTRIBUTION.md) for how a
> release is made.

**Why the file exists.** Tauri generates its own `installer.nsi` from a
template and lets us splice macros into it via
`bundle.windows.nsis.installerHooks`. We use two:

| Hook | What ours does |
|---|---|
| `NSIS_HOOK_PREINSTALL` | closes the GUI exe, kills every `nitida-backend.exe`, then deletes the folder of the old engine |
| `NSIS_HOOK_PREUNINSTALL` | the same, before the uninstaller starts deleting |

The sidecar is the point. `tauri-plugin-updater` ends `install_inner()` with
`std::process::exit(0)`, so `RunEvent::Exit` never fires. Up to 2.1.4
`nitida-backend.exe` therefore outlived the app and kept
`$INSTDIR\nitida-backend\*.dll` open, and the next installer's `File`
instructions could not overwrite them: the install section aborted, and the
machine collected one more orphan per attempt. Since 2.1.5 the page stops the
engine before the update (`prepare_shutdown` in `lib.rs`), and a job object ends
it together with the app. The hooks are for computers that still have such an
orphan, and for the day when both fail. Tauri's stock template already closes the
GUI exe for us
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
the new template (`tauri-apps/tauri`,
`crates/tauri-bundler/src/bundle/windows/nsis/installer.nsi`) against the map in the header before shipping an upgrade.

**Verifying it compiled and ran.** Run the preprocessor locally — this is the
real gate, and it is fast:

```bash
brew install makensis          # or: apt-get install nsis
scripts/check-installer-hooks.sh
```

It feeds the hooks file to `makensis -PPO` inside a harness that reproduces the
defines Tauri has in scope at the insertion points, with `nsis_tauri_utils`
stubbed (that plugin is a Windows DLL). It asserts the file is included, that
**both** hook macros expand, that the kills land in the installer *and* the
uninstaller, and that the stale-key cleanup is reached from `.onGUIInit`. The
names in the harness are its own: it does not read `tauri.conf.json` or
`Cargo.toml`. It also fails if the file stops being pure ASCII: NSIS reads a
BOM-less include in the platform code page, so a stray em dash aborts the
compile on one OS and is silent mojibake on another.

The two failures it catches that nothing else does: a macro renamed so Tauri's
`!ifmacrodef` no longer matches — which expands to **nothing**, silently, with a
perfectly green Windows build — and a guard that never fires because the macro
was never expanded.

**What the Windows CI job can and cannot tell you.** Tauri runs makensis with
`-V1`, which prints errors only: the log jumps straight from
`Running makensis to produce …_x64-setup.exe` to the next bundler step, minutes
later, and the `[nitida-hooks]` `!warning` markers are **invisible in CI**. When
an `!error` guard stops the build, its text is in the log, just before
`Failed to bundle app with makensis`. The job also proves that makensis accepted
the script, because a syntax error aborts the bundle too: if the log later lists
`bundle\nsis\Nitida_<version>_x64-setup.exe`, the hooks compiled. That is the
**version from `tauri.conf.json`, not the tag** — tag `v2.1.5-test` still
produces `Nitida_2.1.5_x64-setup.exe`.

To see the markers, add `--verbose` to the tauri-action `args` of a `-test`
build: makensis then runs with `-V3`. With `-vv` it is `-V4`, which adds a line
per `File`, about 600 of them for the engine.

`matrix.fail-fast` is `false`: when the Windows build breaks, macOS and Linux still
upload, and the public release in this repository has no Windows files. The website and
the installed copies do not get it, because `mirror-release` needs every build. Look at
the job, not only at the release page, and delete that release.

**The static check** (`cd frontend && npx vitest run src/lib/installerHooks.test.ts`)
runs everywhere, with no NSIS installed. It verifies the hook is registered, the
file exists, both macros are defined, both process names are killed, the GUI exe
is never hardcoded, the remaining hardcoded names still match
`tauri.conf.json`, the registry delete is guarded and HKCU-only, and the
block/label/`StrCpy` structure is sane. It is not a compiler.

If `tauri.conf.json` names a hook file that is not in the tree, Tauri dies in
`dunce::canonicalize` before `makensis` starts.

## Versioning

The updater goes by the version in `frontend/src-tauri/tauri.conf.json`, and
everything else must say the same: `frontend/package.json`,
`frontend/package-lock.json` (twice), `frontend/src-tauri/Cargo.toml`,
`frontend/src-tauri/Cargo.lock` (package `nitida`), `VERSION` in
`backend/main.py` and `CITATION.cff` (there with the date). `tests/test_smoke.py`
compares them; the page reads its own from `package.json`.

```bash
# 1. change the version in those places, run the tests, commit
cd backend && python -m pytest tests -q && cd ../frontend && npx vitest run && npm run lint

# 2. a draft of all the installers, to be tried and then deleted
git tag v2.3.0-test && git push origin v2.3.0-test

# 3. the release: published here, copied to nitida-releases, offered by the updater
git tag v2.3.0 && git push origin v2.3.0
```

`release.yml` tries what it has built, and brings nothing to `nitida-releases` when that fails:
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

## Not used any more

`scripts/setup-*`, `scripts/build-*`, `scripts/prewarm-numba-cache.py`, `scripts/entitlements.plist` and
`backend/launcher.py` packed the versions before the desktop app of today, at first with Nuitka, then with PyInstaller.
