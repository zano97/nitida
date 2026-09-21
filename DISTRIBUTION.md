# Nitida — distribution, licensing & releases

How Nitida ships: a **Tauri v2** desktop app wrapping the existing React/Vite UI,
with the Python backend bundled as a **sidecar** (runs fully offline), sold via
**Polar** (Merchant of Record — handles payments, EU VAT and license keys) with
a 6‑month trial. There is **no licensing backend of our own**; the desktop app
validates keys against Polar client‑side.

```
GitHub repo  zano97/Raman_program          # app + releases
  backend/         FastAPI + analysis       → frozen to the sidecar (PyInstaller)
  frontend/        React + Vite UI          → Tauri webview
  frontend/src-tauri/  Tauri v2 shell (Rust): spawns the sidecar, bundles the app
  .github/workflows/release.yml             # builds + publishes installers (Block C)

Marketing site (separate, Astro → Cloudflare Pages)
  Download buttons resolve GitHub release assets at BUILD time;
  Pricing → Polar checkout; "My license" → Polar customer portal.
```

---

## 1 · Run each project locally

### Site (marketing, Astro)
```bash
cd "Raman program website/spectra"
cp .env.example .env        # fill GITHUB_OWNER/REPO, PUBLIC_POLAR_* (optional locally)
pnpm install
pnpm dev                    # http://localhost:4321
pnpm build                  # → dist/  (resolves Download links at build time)
```

### App — web/dev (browser, no Tauri)
```bash
# terminal 1 — backend
cd backend && python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --port 8000
# terminal 2 — frontend
cd frontend && cp .env.example .env.development   # set VITE_POLAR_ORGANIZATION_ID
npm install && npm run dev                          # http://localhost:5173 (proxies /api → :8000)
```

### App — desktop (Tauri + sidecar)
```bash
# 1. Freeze the backend into the sidecar binary (once, or when backend changes)
cd backend && source .venv/bin/activate
pip install "pyinstaller>=6.10" "pyinstaller-hooks-contrib>=2024.9"
python -m PyInstaller --clean --noconfirm nitida-backend.spec
TRIPLE=$(rustc -Vv | sed -n 's/host: //p')
mkdir -p ../frontend/src-tauri/binaries
cp dist/nitida-backend "../frontend/src-tauri/binaries/nitida-backend-$TRIPLE"   # add .exe on Windows

# 2. Run the desktop app (spawns the sidecar on 127.0.0.1:8000)
cd ../frontend && npm install
npm run tauri:dev           # dev shell
npm run tauri:build         # → src-tauri/target/release/bundle/ (.dmg/.msi/.AppImage)
```
Prereqs: Rust (stable) + Tauri v2 system deps (on Linux: `libwebkit2gtk-4.1-dev`, `librsvg2-dev`, `patchelf`, …). The icon set lives in `frontend/src-tauri/icons/` (regen with `npm run tauri icon ../../assets/Nitida.png`).

### Windows: two installers, one of them linked

`bundle.targets` builds both an NSIS `…_x64-setup.exe` and a WiX `…_x64_en-US.msi`.
The site and the updater's `windows-x86_64-nsis` key point at the **setup.exe**;
only the generic `windows-x86_64` key in `latest.json` points at the .msi.

The setup.exe carries `frontend/src-tauri/installer-hooks.nsh` (registered via
`bundle.windows.nsis.installerHooks`), which kills a leftover
`nitida-backend.exe` before copying files and clears an Add/Remove-Programs
entry whose `uninstall.exe` is gone. **BUILD.md → "Windows installer hooks"**
explains why, and what to grep for in the Windows CI job log to prove the hooks
compiled and ran.

Before tagging, make sure that file is committed —
`git ls-files --error-unmatch frontend/src-tauri/installer-hooks.nsh`. If
`tauri.conf.json` names a hook file the tagged tree does not contain, the
Windows job dies before `makensis` runs and (with `fail-fast: false`) the
release goes out with no `setup.exe` at all.

The .msi has none of that: `main.wxs` is `InstallScope="perMachine"` with no
`CloseApplication`/RestartManager handling, so an MSI update cannot close the
sidecar, and a machine that has ever run the .msi makes the NSIS reinstall page
force an `msiexec` uninstall it cannot escape (`PageLeaveReinstall` jumps to
`reinst_uninstall` whenever `$WixMode = 1`, ignoring the radio buttons — and it
checks that *before* the update-mode shortcut). Open item: decide whether to
drop `"msi"` from `bundle.targets`.

---

## 2 · Variables — what, and where

**App, public (client/build — `frontend/.env*`, `VITE_` prefix):**
| Var | Purpose |
|---|---|
| `VITE_POLAR_ORGANIZATION_ID` | required — license validate/activate |
| `VITE_POLAR_BENEFIT_ID` | optional — only if the benefit enforces a device limit |
| `VITE_POLAR_CUSTOMER_PORTAL_URL` | "My license" link |
| `VITE_LICENSE_RECHECK_DAYS` / `VITE_LICENSE_GRACE_DAYS` | anti‑tamper tuning (default 7 / 3) |
| `VITE_API_BASE_URL` | web build only; Tauri auto‑targets the sidecar |

**Site, build‑time + public (`Raman program website/spectra/.env`):**
| Var | Purpose |
|---|---|
| `GITHUB_OWNER` / `GITHUB_REPO` | release repo for Download links (default `zano97`/`Raman_program`) |
| `GITHUB_TOKEN` | optional — raises GitHub API rate limit in CI |
| `PUBLIC_POLAR_CHECKOUT_LINK` | Pricing "Subscribe" target |
| `PUBLIC_POLAR_CUSTOMER_PORTAL_URL` | footer "My license" link |
| `PUBLIC_POLAR_DISCOUNT_CODE` | optional coupon → `?discount_code=` |

**Secrets — CI / Cloudflare only (never in the client):**
| Secret | Where | Purpose |
|---|---|---|
| `CLOUDFLARE_DEPLOY_HOOK_URL` | GitHub Actions secret | rebuild the site after a release |
| `APPLE_*` (certificate, id, password, team) | GitHub Actions | macOS codesign/notarize (optional) |
| `TAURI_SIGNING_PRIVATE_KEY(_PASSWORD)` | GitHub Actions | updater signing (optional) |
| `POLAR_ACCESS_TOKEN`, `POLAR_WEBHOOK_SECRET` | server only | only if you later add programmatic checkout/webhooks |

> Missing signing secrets → CI builds **unsigned** and still succeeds.

---

## 3 · Deploy order (first go‑live)

1. **Set up CI first (Block C).** Push the repo to `zano97/Raman_program`. Run a
   **test build**: either click *Actions → Release → Run workflow*, or push a tag
   `vX.Y.Z-test`. Both create a **draft** release — inspect the `.dmg/.msi/.AppImage`
   artifacts, then delete the draft.
2. **First real release:** push a tag `vX.Y.Z` → published release with installers.
3. **Site on Cloudflare Pages:** connect the site repo, build command `pnpm build`,
   output `dist/`, set the site env vars. The Download buttons now resolve to the
   real assets. (Before any release exists they safely show "Download coming soon"
   → `/releases`.)
4. **Auto‑refresh:** add `CLOUDFLARE_DEPLOY_HOOK_URL` as a GitHub secret so each
   release triggers a site rebuild (the `deploy-site` job), updating links hands‑free.

---

## 4 · Licensing (Polar) & anti‑tamper

Gate logic: `frontend/src/api/license.ts` (+ `lib/licenseStore.ts`).
- Validate against `api.polar.sh/v1/customer-portal/license-keys/validate` (+ `activate` when a device limit applies).
- Trust the **server clock** (HTTP `Date`), never the local clock, for expiry.
- Mandatory online recheck every `RECHECK_DAYS`; limited offline **grace**; then locks.
- **Clock‑rollback** (local time behind last server time) → forces reconnect.
- Key stored via tauri‑plugin‑store (desktop) / localStorage (web).
