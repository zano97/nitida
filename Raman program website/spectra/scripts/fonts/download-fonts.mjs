#!/usr/bin/env node
/**
 * Self-host IBM Plex (Apache 2.0).
 *
 * Strategy: ask Google's CSS API for a stylesheet pretending to be a recent
 * Chrome (so it serves woff2), parse the @font-face URLs that match the
 * latin subset, download each one, write to public/fonts/<name>.woff2.
 *
 * The site never references fonts.googleapis.com / fonts.gstatic.com at
 * runtime — this script is the only place those URLs appear.
 *
 * Run once after install:    pnpm fonts:fetch
 */

import { writeFile, mkdir } from "node:fs/promises";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const outDir = join(here, "..", "..", "public", "fonts");

const CHROME_UA =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 " +
  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";

/**
 * Each entry: requested family/weight/style + the local filename it maps to.
 * Filenames must match what src/styles/fonts.css expects.
 */
const SPECS = [
  { family: "IBM Plex Sans", weight: 300, style: "normal", file: "ibm-plex-sans-300.woff2" },
  { family: "IBM Plex Sans", weight: 400, style: "normal", file: "ibm-plex-sans-400.woff2" },
  { family: "IBM Plex Sans", weight: 500, style: "normal", file: "ibm-plex-sans-500.woff2" },
  { family: "IBM Plex Sans", weight: 600, style: "normal", file: "ibm-plex-sans-600.woff2" },
  { family: "IBM Plex Sans", weight: 700, style: "normal", file: "ibm-plex-sans-700.woff2" },
  { family: "IBM Plex Mono", weight: 400, style: "normal", file: "ibm-plex-mono-400.woff2" },
  { family: "IBM Plex Mono", weight: 500, style: "normal", file: "ibm-plex-mono-500.woff2" },
  { family: "IBM Plex Mono", weight: 600, style: "normal", file: "ibm-plex-mono-600.woff2" },
  { family: "IBM Plex Serif", weight: 300, style: "normal", file: "ibm-plex-serif-300.woff2" },
  { family: "IBM Plex Serif", weight: 400, style: "normal", file: "ibm-plex-serif-400.woff2" },
  { family: "IBM Plex Serif", weight: 500, style: "normal", file: "ibm-plex-serif-500.woff2" },
  { family: "IBM Plex Serif", weight: 300, style: "italic", file: "ibm-plex-serif-300-italic.woff2" },
  { family: "IBM Plex Serif", weight: 400, style: "italic", file: "ibm-plex-serif-400-italic.woff2" },
];

function buildCssUrl(spec) {
  const fam = encodeURIComponent(spec.family);
  // Google CSS2 API axis params:
  //   normal:  &family=<Family>:wght@<weight>
  //   italic:  &family=<Family>:ital,wght@1,<weight>
  if (spec.style === "italic") {
    return `https://fonts.googleapis.com/css2?family=${fam}:ital,wght@1,${spec.weight}&display=swap`;
  }
  return `https://fonts.googleapis.com/css2?family=${fam}:wght@${spec.weight}&display=swap`;
}

async function fetchCss(url) {
  const res = await fetch(url, { headers: { "User-Agent": CHROME_UA } });
  if (!res.ok) throw new Error(`CSS fetch ${url} → ${res.status}`);
  return await res.text();
}

/**
 * Google emits one @font-face per unicode-range subset. We pick the latin
 * subset (the unicode-range that includes basic ASCII U+0000-00FF), which
 * is what the site uses.
 */
function pickLatinUrl(css) {
  // Split on @font-face blocks
  const blocks = css.split("@font-face").slice(1);
  for (const block of blocks) {
    // Match a unicode-range that contains U+0000 (latin block always does)
    const ucRange = /unicode-range:\s*([^;]+);/i.exec(block);
    if (!ucRange) continue;
    const range = ucRange[1].toLowerCase();
    const looksLatin =
      range.includes("u+0000") ||
      range.includes("u+0020") ||
      range.includes("u+0030") ||
      range.includes("u+0040");
    if (!looksLatin) continue;
    const m = /src:\s*url\((https:\/\/[^)]+\.woff2)\)/i.exec(block);
    if (m) return m[1];
  }
  // Fallback: first woff2 url found
  const m = /src:\s*url\((https:\/\/[^)]+\.woff2)\)/i.exec(css);
  return m ? m[1] : null;
}

async function downloadFont(url, dest) {
  const res = await fetch(url, { headers: { "User-Agent": CHROME_UA } });
  if (!res.ok) throw new Error(`woff2 fetch ${url} → ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  await writeFile(dest, buf);
  return buf.length;
}

async function main() {
  if (!existsSync(outDir)) await mkdir(outDir, { recursive: true });
  let total = 0;
  for (const spec of SPECS) {
    const dest = join(outDir, spec.file);
    try {
      const cssUrl = buildCssUrl(spec);
      const css = await fetchCss(cssUrl);
      const woffUrl = pickLatinUrl(css);
      if (!woffUrl) {
        console.error(`  ✗ could not extract woff2 url for ${spec.family} ${spec.weight} ${spec.style}`);
        continue;
      }
      const bytes = await downloadFont(woffUrl, dest);
      total += bytes;
      console.log(`  ✓ ${spec.file.padEnd(38)} ${(bytes / 1024).toFixed(1).padStart(6)} KB`);
    } catch (err) {
      console.error(`  ✗ ${spec.file}: ${err && err.message ? err.message : err}`);
    }
  }
  console.log(`\nDone. Total: ${(total / 1024).toFixed(1)} KB across ${SPECS.length} files.`);
  console.log(`Output: ${outDir}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
