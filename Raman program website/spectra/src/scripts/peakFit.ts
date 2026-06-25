import { clamp, lorentzian } from './utils';

interface PeakHandle {
  x: number;
  gamma: number;
  amp: number;
  color: string;
}

type LangAccessor = () => 'it' | 'en';

export function initPeakFit(getLang: LangAccessor): void {
  const svg = document.getElementById('peakfit-svg') as SVGSVGElement | null;
  if (!svg) return;
  const W = 600;
  const H = 380;
  const base = H - 36;
  const peaks: PeakHandle[] = [
    { x: 180, gamma: 22, amp: 110, color: 'oklch(0.72 0.11 185)' },
    { x: 320, gamma: 26, amp: 160, color: 'oklch(0.65 0.14 15)' },
    { x: 460, gamma: 22, amp: 95, color: 'oklch(0.75 0.12 70)' },
  ];
  let dragging: number | null = null;
  let probeVisible = false;
  let probeX = 0;

  const X_MIN = 1200;
  const X_MAX = 1700;
  const pxToCm = (px: number) => X_MIN + (px / W) * (X_MAX - X_MIN);
  const sumAt = (x: number): number => {
    let y = 0;
    for (const p of peaks) y += lorentzian(x, p.x, p.gamma, p.amp);
    return y;
  };

  function render(): void {
    if (!svg) return;
    const samples = 400;
    let sumD = '';
    for (let i = 0; i <= samples; i++) {
      const x = (i / samples) * W;
      let y = 0;
      for (const p of peaks) y += lorentzian(x, p.x, p.gamma, p.amp);
      sumD += (i === 0 ? 'M' : 'L') + x.toFixed(2) + ',' + (base - y).toFixed(2) + ' ';
    }
    let html = '';
    for (let g = 1; g < 4; g++) {
      const gy = (g / 4) * (base - 30) + 30;
      html += `<line x1="0" x2="${W}" y1="${gy}" y2="${gy}" stroke="oklch(0.90 0.008 85)" stroke-width="1"/>`;
    }
    html += `<line x1="0" x2="${W}" y1="${base}" y2="${base}" stroke="oklch(0.78 0.012 85)" stroke-width="1"/>`;
    peaks.forEach((p) => {
      let d = '';
      for (let i = 0; i <= samples; i++) {
        const x = (i / samples) * W;
        const y = lorentzian(x, p.x, p.gamma, p.amp);
        d += (i === 0 ? 'M' : 'L') + x.toFixed(2) + ',' + (base - y).toFixed(2) + ' ';
      }
      html += `<path d="${d}" stroke="${p.color}" stroke-width="1.3" fill="none" stroke-dasharray="4 3" opacity="0.85"/>`;
    });
    html += `<path d="${sumD}" stroke="var(--ink)" stroke-width="2" fill="none"/>`;
    peaks.forEach((p, i) => {
      const px = p.x;
      const py = base - lorentzian(p.x, p.x, p.gamma, p.amp);
      html += `<line x1="${px}" x2="${px}" y1="${py}" y2="${base}" stroke="${p.color}" stroke-width="1" stroke-dasharray="2 2" opacity="0.5"/>`;
      html += `<circle cx="${px}" cy="${py}" r="8" fill="${p.color}" stroke="white" stroke-width="2" data-handle="${i}" style="cursor: grab;"/>`;
      html += `<circle cx="${px}" cy="${py}" r="14" fill="${p.color}" opacity="0.18" data-handle="${i}" style="cursor: grab;"/>`;
    });
    svg.innerHTML = html;
    if (probeVisible) drawProbe();
    const r2 = (
      0.9987 -
      Math.abs(peaks[1]!.x - 320) * 0.0001 -
      Math.abs(peaks[0]!.x - 180) * 0.00008
    ).toFixed(4);
    const stats = document.getElementById('peakfit-stats');
    if (stats) stats.textContent = 'R² ' + (getLang() === 'en' ? r2 : r2.replace('.', ','));
  }

  function drawProbe(): void {
    if (!svg) return;
    const old = svg.querySelector('#probe-g');
    if (old) old.remove();
    if (!probeVisible) return;
    const x = probeX;
    const y = sumAt(x);
    const py = base - y;
    const cm = pxToCm(x).toFixed(0);
    const intensity = y.toFixed(0);
    const NS = 'http://www.w3.org/2000/svg';
    const g = document.createElementNS(NS, 'g');
    g.setAttribute('id', 'probe-g');
    g.setAttribute('pointer-events', 'none');
    g.innerHTML =
      '<line x1="' + x + '" x2="' + x + '" y1="20" y2="' + base + '" stroke="oklch(0.55 0.04 250)" stroke-width="1" stroke-dasharray="3 3" opacity="0.7"/>' +
      '<circle cx="' + x + '" cy="' + py + '" r="5" fill="white" stroke="var(--ink)" stroke-width="1.6"/>' +
      '<rect x="' + (x > W - 130 ? x - 124 : x + 10) + '" y="28" width="116" height="36" rx="4" fill="oklch(0.99 0.005 85)" stroke="oklch(0.85 0.01 85)"/>' +
      '<text x="' + (x > W - 130 ? x - 116 : x + 18) + '" y="42" font-family="ui-monospace, Menlo, monospace" font-size="10.5" fill="var(--ink-muted)" letter-spacing="0.04em">' + cm + ' cm⁻¹</text>' +
      '<text x="' + (x > W - 130 ? x - 116 : x + 18) + '" y="56" font-family="ui-monospace, Menlo, monospace" font-size="11" fill="var(--ink)" font-weight="600">I = ' + intensity + '</text>';
    svg.appendChild(g);
  }

  render();

  function getXY(evt: PointerEvent): { x: number; y: number } {
    if (!svg) return { x: 0, y: 0 };
    const rect = svg.getBoundingClientRect();
    const px = ((evt.clientX - rect.left) / rect.width) * W;
    const py = ((evt.clientY - rect.top) / rect.height) * H;
    return { x: px, y: py };
  }

  svg.addEventListener('pointerdown', (e) => {
    const target = e.target as Element | null;
    const t = target?.closest('[data-handle]') as HTMLElement | null;
    if (!t) return;
    dragging = parseInt(t.dataset.handle ?? '0', 10);
    svg.setPointerCapture(e.pointerId);
  });
  svg.addEventListener('pointermove', (e) => {
    const { x, y } = getXY(e);
    if (dragging !== null) {
      const p = peaks[dragging]!;
      p.x = clamp(x, 40, W - 40);
      p.amp = clamp(base - y, 40, 220);
      render();
      return;
    }
    const target = e.target as Element | null;
    const onHandle = target?.closest && target.closest('[data-handle]');
    if (onHandle) {
      probeVisible = false;
      drawProbe();
      return;
    }
    probeVisible = true;
    probeX = clamp(x, 0, W);
    drawProbe();
  });
  svg.addEventListener('pointerleave', () => {
    dragging = null;
    probeVisible = false;
    drawProbe();
  });
  svg.addEventListener('pointerup', () => {
    dragging = null;
  });
}
