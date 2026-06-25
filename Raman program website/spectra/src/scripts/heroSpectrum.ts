import { buildPath, clamp, type Peak3 } from './utils';

const HERO_PEAKS: ReadonlyArray<Peak3> = [
  [140, 40, 140],
  [340, 55, 180],
  [560, 38, 150],
  [820, 70, 200],
  [1080, 42, 170],
  [1340, 55, 180],
  [1620, 40, 160],
  [1820, 50, 140],
];

let heroSvg: SVGSVGElement | null = null;

export function initHeroSpectrum(): void {
  heroSvg = document.getElementById('hero-curves') as SVGSVGElement | null;
  if (!heroSvg) return;
  renderHero(1, 1);
}

export function renderHero(intensity = 1, stretch = 1): void {
  if (!heroSvg) return;
  const W = 1920;
  const H = 320;
  const baseline = H - 28;
  const cx = W / 2;
  const peaks: Peak3[] = HERO_PEAKS.map(([x, g, a]) => [
    cx + (x - cx) * stretch,
    g * (0.85 + stretch * 0.15),
    a * intensity,
  ]);
  const top = buildPath(W, H, baseline, peaks);
  const fill = top + 'L' + W + ',' + H + ' L0,' + H + ' Z';
  const opacityStop = clamp(0.34 * intensity, 0, 1);
  heroSvg.innerHTML = `
    <defs><linearGradient id="hb" x1="0" x2="0" y1="0" y2="1">
      <stop offset="0" stop-color="oklch(0.70 0.17 25)" stop-opacity="${opacityStop}"/>
      <stop offset="1" stop-color="oklch(0.70 0.17 25)" stop-opacity="0"/>
    </linearGradient></defs>
    <path d="${fill}" fill="url(#hb)"/>
    <path d="${top}" stroke="oklch(0.70 0.17 25)" stroke-width="1.7" fill="none" opacity="${0.55 + 0.35 * Math.min(intensity, 1.5)}"/>
  `;
}
