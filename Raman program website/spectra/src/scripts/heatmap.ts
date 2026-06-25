import { clamp } from './utils';

export function initHeatmap(): void {
  const grid = document.getElementById('heatmap-grid');
  if (!grid) return;
  const cols = 24;
  const rows = 18;
  const stops: Array<[number, [number, number, number]]> = [
    [0.0, [0.20, 0.05, 280]],
    [0.25, [0.35, 0.15, 285]],
    [0.55, [0.55, 0.18, 25]],
    [0.80, [0.80, 0.16, 70]],
    [1.0, [0.95, 0.10, 100]],
  ];
  let html = '';
  const clusterOfCell: Array<'A' | 'B' | 'C' | 'D'> = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v1 = Math.exp(-(((c - 7) ** 2) / 24 + ((r - 6) ** 2) / 18));
      const v2 = 0.6 * Math.exp(-(((c - 17) ** 2) / 28 + ((r - 12) ** 2) / 22));
      const v = clamp(0.12 + v1 * 0.85 + v2 * 0.7 + (Math.random() - 0.5) * 0.08, 0, 1);
      let cluster: 'A' | 'B' | 'C' | 'D' = 'D';
      if (v > 0.72) cluster = 'A';
      else if (v > 0.48) cluster = 'B';
      else if (v > 0.28) cluster = 'C';
      clusterOfCell.push(cluster);
      let col = stops[stops.length - 1]![1];
      for (let i = 0; i < stops.length - 1; i++) {
        if (v >= stops[i]![0] && v <= stops[i + 1]![0]) {
          const t = (v - stops[i]![0]) / (stops[i + 1]![0] - stops[i]![0]);
          const a = stops[i]![1];
          const b = stops[i + 1]![1];
          col = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
          break;
        }
      }
      html += `<div style="background:oklch(${col[0].toFixed(3)} ${col[1].toFixed(3)} ${col[2].toFixed(3)}); opacity: 0; transition: opacity 0.35s ease, filter 0.35s ease;"></div>`;
    }
  }
  grid.innerHTML = html;
  const cells = grid.querySelectorAll<HTMLElement>('div');
  const orders: number[] = [];
  const maxOrder = (rows - 1) + (cols - 1);
  cells.forEach((c, i) => {
    const r = Math.floor(i / cols);
    const co = i % cols;
    orders.push((r + co) / maxOrder);
    c.style.transition = 'filter 0.35s ease, opacity 0.35s ease';
  });

  let activeCluster: 'all' | 'A' | 'B' | 'C' | 'D' = 'all';
  let scrollT = 0;

  const overlay = document.getElementById('heatmap-overlay');
  const clusterColors: Record<'A' | 'B' | 'C' | 'D', string> = {
    A: 'oklch(0.85 0.16 95)',
    B: 'oklch(0.75 0.18 25)',
    C: 'oklch(0.70 0.15 290)',
    D: 'oklch(0.62 0.06 260)',
  };

  function clusterAt(r: number, c: number): 'A' | 'B' | 'C' | 'D' | null {
    if (r < 0 || r >= rows || c < 0 || c >= cols) return null;
    return clusterOfCell[r * cols + c]!;
  }

  function buildClusterPaths(): Record<'A' | 'B' | 'C' | 'D', string> {
    const paths: Record<'A' | 'B' | 'C' | 'D', string> = { A: '', B: '', C: '', D: '' };
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cl = clusterAt(r, c);
        if (!cl) continue;
        if (clusterAt(r - 1, c) !== cl) paths[cl] += `M${c} ${r} L${c + 1} ${r} `;
        if (clusterAt(r + 1, c) !== cl) paths[cl] += `M${c} ${r + 1} L${c + 1} ${r + 1} `;
        if (clusterAt(r, c - 1) !== cl) paths[cl] += `M${c} ${r} L${c} ${r + 1} `;
        if (clusterAt(r, c + 1) !== cl) paths[cl] += `M${c + 1} ${r} L${c + 1} ${r + 1} `;
      }
    }
    return paths;
  }

  const clusterPaths = buildClusterPaths();
  let overlayDrawn = false;

  function drawClusterOverlay(): void {
    if (!overlay) return;
    const showAtAll = scrollT > 0.55;
    if (!showAtAll) {
      overlay.innerHTML = '';
      overlayDrawn = false;
      return;
    }
    if (!overlayDrawn) {
      let h = '';
      for (const k of ['A', 'B', 'C', 'D'] as const) {
        h += `<path d="${clusterPaths[k]}" stroke="${clusterColors[k]}" data-cluster-path="${k}"/>`;
      }
      overlay.innerHTML = h;
      overlayDrawn = true;
    }
    overlay.querySelectorAll<SVGPathElement>('[data-cluster-path]').forEach((p) => {
      const k = p.dataset.clusterPath as 'A' | 'B' | 'C' | 'D';
      const isActive = activeCluster === 'all' || activeCluster === k;
      p.style.opacity = isActive ? '0.85' : '0';
      p.style.strokeWidth = activeCluster === k ? '0.18' : '0.08';
    });
  }

  const SWEEP_WINDOW = 0.18;

  function paint(): void {
    cells.forEach((c, i) => {
      const start = orders[i]! * (1 - SWEEP_WINDOW);
      const scrollOpacity = clamp((scrollT - start) / SWEEP_WINDOW, 0, 1);
      const matches = activeCluster === 'all' || clusterOfCell[i] === activeCluster;
      const finalOpacity = scrollOpacity * (matches ? 1 : 0.18);
      c.style.opacity = finalOpacity.toFixed(3);
      c.style.transform = 'none';
      c.style.filter = matches ? 'none' : 'grayscale(0.85) brightness(0.85)';
    });
    drawClusterOverlay();
  }

  function updateHeatmap(): void {
    const section = grid!.closest('.feature-illus') || grid!.parentElement;
    if (!section) return;
    const rect = (section as HTMLElement).getBoundingClientRect();
    const vh = window.innerHeight;
    const enter = vh * 0.9;
    const exit = rect.height * 0.5 - vh * 0.15;
    scrollT = clamp((enter - rect.top) / (enter - exit), 0, 1);
    paint();
  }

  window.addEventListener('scroll', updateHeatmap, { passive: true });
  window.addEventListener('resize', updateHeatmap);
  updateHeatmap();

  document.querySelectorAll<HTMLButtonElement>('#heatmap-clusters .hm-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      document.querySelectorAll('#heatmap-clusters .hm-chip').forEach((x) => x.classList.remove('active'));
      chip.classList.add('active');
      activeCluster = (chip.dataset.cluster ?? 'all') as 'all' | 'A' | 'B' | 'C' | 'D';
      paint();
    });
  });
}
