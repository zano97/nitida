# How Nitida is released

For whoever publishes Nitida. To build the app on your own computer see [`BUILD.md`](BUILD.md).

| Where | What |
|---|---|
| `zano97/nitida`, this repository | The source code. GitHub Actions builds the installers here |
| [`zano97/nitida-releases`](https://github.com/zano97/nitida-releases) | The published installers, and `latest.json` for the updater. The website and every installed copy look here, so give people links to this one |
| `zano97/nitida-website` | The website and the user guide: Astro, on Cloudflare Pages |

## Publish a version

1. Change the version number everywhere and run the tests: [`BUILD.md`, Versioning](BUILD.md#versioning). The commit must
   not have `[skip ci]` in its message: GitHub may then start nothing for the tag either.
2. Push a tag that ends in `-test`, such as `v2.3.0-test`. It builds everything into a draft, which only people with write
   access see. Try it, then delete the draft and the tag.
3. Push the tag `v2.3.0`. That is the release.
4. Write what has changed into the notes of the new release in `nitida-releases`. The workflow puts only one line there;
   leave its link to the source code.

[`release.yml`](.github/workflows/release.yml) does the work, in this order. When a step before `mirror-release` fails, the
website and the installed copies get nothing. The release in this repository is public all the same, because `build` makes
it before `try-app` has tried it: delete it and the tag before you try again.

| Job | What it does |
|---|---|
| `may-publish` | Checks that the key for `nitida-releases` still works |
| `build` | Packs the engine with PyInstaller, tries it (`scripts/try_engine.py`), and builds the installers for macOS (Apple silicon), Windows and Linux |
| `try-app` | Installs the new version over the published one while that is open, uses it and removes it, on Windows and Ubuntu (`scripts/try_app.py`) |
| `mirror-release` | Copies the installers to `nitida-releases`. From now on the installed copies offer the update |
| `deploy-site` | Builds the website again, so that its download buttons lead to the new files |

With a `-test` tag, or with the button *Run workflow*, the last two do not run.

## The two Windows installers

- **`…_x64-setup.exe`** installs for one person, without administrator rights, into `%LOCALAPPDATA%\Nitida`. The website
  offers this one. It carries `installer-hooks.nsh`, explained in
  [`BUILD.md`](BUILD.md#windows-installer-hooks).
- **`…_x64_en-US.msi`** installs for everybody into `C:\Program Files\Nitida` and asks for administrator rights. It is the
  one for computers of an institution that lets programs run only from there. It has no hooks: that the engine ends
  together with the app is up to the app itself (the job object in `frontend/src-tauri/src/lib.rs`).

Do not use both on one computer: once the `.msi` has been installed, the `setup.exe` insists on removing it first, and does
not let you go on without that.

## Settings and secrets

`frontend/.env.production` holds what goes into the installers. All of it is public.

| Name | Purpose |
|---|---|
| `VITE_POLAR_ORGANIZATION_ID` | With it the app asks for a license key, without it it does not |
| `VITE_POLAR_BENEFIT_ID` | Only when a key may be used on a limited number of computers. The app then sends Polar the kind of computer too, so the README and the privacy page of the website must say it |
| `VITE_POLAR_CUSTOMER_PORTAL_URL` | Where *Settings → License* leads for the plan and the receipts |
| `VITE_LICENSING_EMAIL` | The support address on the activation page |
| `VITE_LICENSE_RECHECK_DAYS`, `VITE_LICENSE_GRACE_DAYS` | Days between two checks of the key (7), and days more without internet (3) |

The secrets are in the settings of this repository, under *Actions*. A pull request from outside never sees them.

| Name | Purpose |
|---|---|
| `RELEASES_TOKEN` | Writes to `nitida-releases` |
| `TAURI_SIGNING_PRIVATE_KEY`, `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` | Sign the updates. Every installed copy accepts what is signed with this key: without it there are no updates, and whoever has it can send one to everybody |
| `CLOUDFLARE_DEPLOY_HOOK_URL` | Builds the website again after a release |
| `APPLE_…` | Not set, and not enough alone. In `release.yml` the lines that pass them on are comments, `hardenedRuntime` is off in `tauri.conf.json`, and Tauri does not sign the engine. With all of that done Apple could check the app, and macOS would open it without a warning |

## The license key

Installers ask for a license key, which is free: people pay what they want, even nothing. The keys come from
[Polar](https://polar.sh), and the app asks Polar directly whether a key is valid; there is no server of our own. Whoever
builds Nitida from the source code can leave the question out, and may do so.

The rules are in [`license.ts`](frontend/src/api/license.ts):

- The key is checked when it is entered and then every 7 days, with 3 more days when there is no internet.
- Whether a key has expired is decided by the clock of the server. When the clock of the computer is behind the last answer
  of the server, the app wants to connect again.
- The key is stored by Tauri's store in the installed app, and in the browser's storage otherwise.
