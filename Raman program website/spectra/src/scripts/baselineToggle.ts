import { lorentzian } from './utils';

type LangAccessor = () => 'it' | 'en';

export function initBaselineToggle(getLang: LangAccessor): void {
  const svg = document.getElementById('baseline-svg') as SVGSVGElement | null;
  if (!svg) return;
  const W = 600;
  const H = 320;
  const base = H - 24;
  const peaks: ReadonlyArray<[number, number, number]> = [
    [180, 16, 90],
    [330, 14, 150],
    [420, 20, 75],
  ];
  const samples = 400;

  function rawY(x: number): number {
    let pk = 0;
    for (const p of peaks) pk += lorentzian(x, p[0], p[1], p[2]);
    return base - trueBaseline(x) - pk * 0.6;
  }

  function trueBaseline(x: number): number {
    return 70 * Math.exp(-Math.pow((x - W * 0.7) / 280, 2)) + 30 * (x / W) + 18;
  }

  function rawPath(): string {
    let d = '';
    for (let i = 0; i <= samples; i++) {
      const x = (i / samples) * W;
      d += (i === 0 ? 'M' : 'L') + x.toFixed(2) + ',' + rawY(x).toFixed(2) + ' ';
    }
    return d;
  }

  function baselineY(method: string, x: number): number {
    if (method === 'arpls') return 70 * Math.exp(-Math.pow((x - W * 0.7) / 280, 2)) + 30 * (x / W) + 18 + Math.sin(x / 40) * 1.2;
    if (method === 'poly') return 12 + 0.00018 * x * x + 24 * (x / W) + 6 * Math.sin(x / 180);
    if (method === 'snip') return 58 * Math.exp(-Math.pow((x - W * 0.66) / 240, 2)) + 26 * (x / W) + 22 + 4 * Math.sin(x / 70);
    if (method === 'rolling') return 30 + 22 * Math.sin(x / 90) + 16 * (x / W) + 14 * Math.cos(x / 55);
    if (method === 'rubber') return 18 + 6 * Math.sin(x / 300) + 12 * (x / W);
    return 0;
  }

  function corrPath(method: string): string {
    let d = '';
    for (let i = 0; i <= samples; i++) {
      const x = (i / samples) * W;
      const est = baselineY(method, x);
      const tru = trueBaseline(x);
      let pk = 0;
      for (const p of peaks) pk += lorentzian(x, p[0], p[1], p[2]);
      const residual = tru - est;
      const corrZero = base - 12;
      const yVal = corrZero - pk * 0.6 - residual;
      d += (i === 0 ? 'M' : 'L') + x.toFixed(2) + ',' + yVal.toFixed(2) + ' ';
    }
    return d;
  }

  function baselinePath(method: string): string {
    let d = '';
    for (let i = 0; i <= samples; i++) {
      const x = (i / samples) * W;
      const y = baselineY(method, x);
      d += (i === 0 ? 'M' : 'L') + x.toFixed(2) + ',' + (base - y).toFixed(2) + ' ';
    }
    return d;
  }

  function render(method: string): void {
    if (!svg) return;
    const raw = rawPath();
    if (method === 'raw') {
      svg.innerHTML = `<path d="${raw}" stroke="oklch(0.55 0.06 250)" stroke-width="1.6" fill="none"/>`;
      return;
    }
    const bl = baselinePath(method);
    const corr = corrPath(method);
    let rms = 0;
    let n = 0;
    for (let i = 0; i <= samples; i++) {
      const x = (i / samples) * W;
      const distToPeak = Math.min(...peaks.map((p) => Math.abs(x - p[0])));
      if (distToPeak > 60) {
        const est = baselineY(method, x);
        const tru = 70 * Math.exp(-Math.pow((x - W * 0.7) / 280, 2)) + 30 * (x / W) + 18;
        const r = est - tru;
        rms += r * r;
        n++;
      }
    }
    rms = Math.sqrt(rms / Math.max(n, 1));
    const quality = rms < 2 ? 'arPLS' : rms < 8 ? 'good' : rms < 20 ? 'fair' : 'poor';
    const isEn = getLang() === 'en';
    const qLabel = isEn
      ? `residual RMS ${rms.toFixed(1)} · ${quality}`
      : `RMS residuo ${rms.toFixed(1).replace('.', ',')} · ${
          quality === 'good' ? 'buono' : quality === 'fair' ? 'discreto' : quality === 'poor' ? 'scarso' : quality
        }`;
    svg.innerHTML = `
      <line x1="0" x2="${W}" y1="${base - 12}" y2="${base - 12}" stroke="oklch(0.85 0.01 85)" stroke-width="1" stroke-dasharray="2 4"/>
      <path d="${raw}" stroke="oklch(0.65 0.04 250)" stroke-width="1.4" fill="none" opacity="0.45" stroke-dasharray="3 3"/>
      <path d="${bl}" stroke="oklch(0.55 0.10 60)" stroke-width="1.4" fill="none" opacity="0.7"/>
      <path d="${corr}" stroke="oklch(0.70 0.17 25)" stroke-width="2" fill="none">
        <animate attributeName="stroke-dasharray" from="0,1500" to="1500,0" dur="0.5s" fill="freeze"/>
      </path>
      <text x="${W - 14}" y="22" text-anchor="end" font-family="ui-monospace, Menlo, monospace" font-size="10" fill="oklch(0.55 0.04 250)" letter-spacing="0.04em">${qLabel}</text>
    `;
  }

  render('arpls');
  document.querySelectorAll<HTMLButtonElement>('.baseline-toggle button').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('.baseline-toggle button').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      render(b.dataset.method ?? 'arpls');
    });
  });
}
