# Nitida — Marketing Site

Sito di marketing di Nitida (suite di analisi Raman). Astro 4 + TypeScript, interamente statico, host-agnostico.

---

## Avvio rapido

Requisiti: **Node ≥ 20**, **pnpm 9** (o npm / yarn / bun).

```bash
pnpm install
pnpm fonts:fetch    # scarica IBM Plex woff2 in public/fonts/ (una sola volta)
pnpm dev            # http://localhost:4321
pnpm build          # genera dist/
pnpm preview        # serve dist/ in locale
```

I file sotto `public/fonts/` sono già committati nel repo, quindi `fonts:fetch` serve solo se vuoi rigenerarli o se aggiungi nuovi pesi.

---

## Stack

- **Astro 4** in modalità statica (zero JS sulle parti non interattive, idratazione mirata sulle 6 demo SVG).
- **TypeScript strict** per i18n, scroll engine, demo.
- **CSS modulare**: token OKLCH globali (`src/styles/`) + stili scoped per componente. Fallback sRGB automatico via `@supports` per Safari < 15.4.
- **Font self-hosted** (IBM Plex, Apache 2.0) in `public/fonts/`. Nessuna chiamata a `fonts.googleapis.com` in runtime → nessuna esposizione GDPR/Schrems II.
- **i18n a route reali**: `/` (italiano, default) e `/en/` (inglese). Hreflang automatico, sitemap multilingua.

---

## Struttura

```
spectra/
├─ astro.config.mjs           ← config i18n, sitemap, build
├─ src/
│  ├─ i18n/                   ← dizionari tipizzati IT/EN
│  ├─ styles/                 ← tokens, base, animazioni, aurora, fonts, global
│  ├─ scripts/                ← TS modulare: scrollEngine, demo, observer
│  ├─ layouts/BaseLayout.astro
│  ├─ components/
│  │  ├─ Nav.astro, Footer.astro, AuroraBg.astro, Home.astro
│  │  └─ sections/            ← Hero, Marquee, Problem, Features, Numbers, Compare, Pricing, Faq, Cta
│  └─ pages/                  ← /, /en/, 404, privacy, cookie-policy, note-legali (×2 lingue)
├─ public/
│  ├─ fonts/                  ← IBM Plex woff2 (~197 KB totali)
│  ├─ favicon.svg + icon-*.png + site.webmanifest + og-image.svg
│  ├─ robots.txt
│  ├─ _headers                ← Cloudflare Pages / Netlify
│  └─ .htaccess               ← Apache shared hosting
├─ vercel.json                ← Vercel
├─ nginx.conf.example         ← VPS Nginx (snippet di riferimento)
└─ scripts/fonts/download-fonts.mjs
```

---

## Sicurezza

Header applicati a ogni risposta:

- **Content-Security-Policy** stretta: solo `'self'`, niente terze parti, niente inline `<script>`.
- **HSTS** (`max-age=63072000; includeSubDomains; preload`) → preload-list ready.
- **X-Frame-Options: DENY**, **X-Content-Type-Options: nosniff**, **Referrer-Policy: strict-origin-when-cross-origin**.
- **Permissions-Policy** che disabilita camera/microfono/geolocation/payment/usb/FLoC.
- **Cross-Origin-Opener-Policy** e **Cross-Origin-Resource-Policy** entrambi `same-origin`.

Lo stesso set è replicato in 4 formati (`_headers`, `vercel.json`, `.htaccess`, `nginx.conf.example`) per essere applicato qualunque sia l'host di destinazione.

Verifica dopo deploy: `securityheaders.com` (target A+), `observatory.mozilla.org` (target A+).

---

## Compliance legale

Il sito include:

- **`/privacy`** + **`/en/privacy`** — informativa GDPR art. 13 completa, inclusa la dichiarazione esplicita che i font sono self-hosted (no trasferimento dati a Google).
- **`/cookie-policy`** + **`/en/cookie-policy`** — dichiarazione "no cookie", allineata Provv. Garante 10/06/2021. Nessun banner perché realmente cookieless.
- **`/note-legali`** + **`/en/legal-notice`** — scaffolding pronto, con commento HTML `<!-- TODO -->` ai campi da completare prima del go-live (P.IVA, sede, REA, capitale sociale, PEC). Il link nel footer è commentato finché non vengono inseriti i dati.
- **Disclaimer in pagina**:
  - asterisco e nota *"Dati indicativi su workflow tipico"* nella sezione Numbers;
  - *"Prezzi IVA esclusa"* nella sezione Pricing;
  - *"Strumento per uso di ricerca scientifica. Non destinato a uso diagnostico clinico"* a piè footer (protegge da rischio MDR / Reg. UE 2017/745).

### Cosa va completato prima del go-live

Cerca nel codice tutte le occorrenze di `TODO` (sono in commenti HTML `<!-- TODO -->`):

```bash
grep -rn "TODO" src/pages
```

I campi da riempire sono:

- `src/pages/note-legali.astro` e `src/pages/en/legal-notice.astro` — dati art. 2250 c.c. (ragione sociale, sede, P.IVA, REA, ecc.).
- `src/pages/privacy.astro` e `src/pages/en/privacy.astro` — nominativo titolare del trattamento.
- `src/components/Footer.astro` — riabilitare il link "Note legali" decommentando il blocco indicato, una volta che la pagina è completa.

---

## Download, abbonamenti e licenza

Copia `.env.example` → `.env` e compila le variabili.

- **Download** (`src/components/sections/Download.astro`): i link a macOS/Windows/Linux
  vengono risolti **a build time** (Node, durante `pnpm build`) interrogando
  `api.github.com/.../releases/latest` di `GITHUB_OWNER/GITHUB_REPO` e abbinando
  gli asset per **estensione** (`.dmg` · `.msi`/`.exe` · `.AppImage`). Gli URL sono
  incorporati nell'HTML statico: **nessun fetch a runtime**, quindi la CSP
  (`connect-src 'self'`, cookieless) resta intatta. Se non esiste ancora una
  release (404), i pulsanti mostrano "Download in arrivo" e puntano a `/releases`.
- **Pricing → Polar**: la CTA dei piani a pagamento punta a `PUBLIC_POLAR_CHECKOUT_LINK`
  (navigazione top-level, niente fetch). Coupon via `PUBLIC_POLAR_DISCOUNT_CODE`
  (→ `?discount_code=`).
- **"La mia licenza"** (footer) → `PUBLIC_POLAR_CUSTOMER_PORTAL_URL` (portale Polar).

Variabili (vedi `.env.example`): `GITHUB_OWNER`, `GITHUB_REPO`, `GITHUB_TOKEN` (opz.),
`PUBLIC_POLAR_CHECKOUT_LINK`, `PUBLIC_POLAR_CUSTOMER_PORTAL_URL`, `PUBLIC_POLAR_DISCOUNT_CODE` (opz.).

> Poiché i link Download sono incorporati a build time, **il sito va ricostruito
> quando esce una release**. Il workflow dell'app (`.github/workflows/release.yml`)
> chiama il **deploy hook** di Cloudflare (`CLOUDFLARE_DEPLOY_HOOK_URL`) dopo ogni
> release per rigenerare il sito automaticamente.

---

## Deploy

La build produce `dist/` 100% statico. Deployabile su qualsiasi hosting.

### Cloudflare Pages (consigliato)

1. Push a un repo GitHub.
2. Cloudflare → Pages → Create project → Connect repo.
3. Build command: `pnpm build` · Output directory: `dist`.
4. Environment: Node 20. Imposta le variabili `GITHUB_*` e `PUBLIC_POLAR_*`.
5. Aggiungi il custom domain dalla dashboard Cloudflare.
6. Gli header in `public/_headers` vengono applicati automaticamente.
7. **Deploy hook**: Settings → Builds & deployments → crea un Deploy Hook e
   mettilo nel secret GitHub `CLOUDFLARE_DEPLOY_HOOK_URL` dell'app, così ogni
   release rigenera i link di Download.

### Netlify

Stesso flusso. Build `pnpm build`, publish dir `dist`. Header letti da `public/_headers`.

### Vercel

Stesso flusso. Build `pnpm build`, output `dist`. Header letti da `vercel.json` (committato in root).

### GitHub Pages

Aggiungi una GitHub Action che fa `pnpm install && pnpm build` e pubblica `dist`. Limite: GitHub Pages non supporta header HTTP custom → CSP e HSTS non si applicano. Accettabile come fallback ma preferisci uno degli altri host per produzione.

### Apache shared hosting (Aruba, Register, ecc.)

1. `pnpm build` in locale.
2. Carica `dist/*` via FTP/rsync nella document root.
3. `dist/.htaccess` (incluso perché in `public/.htaccess`) applica gli header e il routing.
4. Verifica su `https://<dominio>/.htaccess` non sia accessibile (lo è solo se Apache è mal configurato).

### Nginx VPS

1. `pnpm build` in locale.
2. `rsync -avz dist/ user@server:/var/www/nitida/dist/`.
3. Copia il blocco da `nginx.conf.example` nel sito Nginx, sostituisci `<DOMAIN>` e `<PATH>`, ricarica.
4. Certbot per i certificati TLS.

### Verifica post-deploy

```bash
curl -I https://<dominio>
# devi vedere: Content-Security-Policy, Strict-Transport-Security, X-Frame-Options, ecc.
```

Test online: [securityheaders.com](https://securityheaders.com), [observatory.mozilla.org](https://observatory.mozilla.org).

---

## Licenze e attribuzioni

- **Astro** — MIT.
- **IBM Plex** (Sans, Mono, Serif) — Apache 2.0.
- Codice sorgente del sito — © 2026 Orizon. Tutti i diritti riservati.
