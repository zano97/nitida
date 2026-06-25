export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

export const clamp = (v: number, a: number, b: number): number =>
  Math.max(a, Math.min(b, v));

export const smoothstep = (t: number): number => t * t * (3 - 2 * t);

export const ease = (t: number): number => 1 - Math.pow(1 - t, 3);

export function lorentzian(x: number, x0: number, gamma: number, amp: number): number {
  const g2 = gamma * gamma;
  return (amp * g2) / ((x - x0) * (x - x0) + g2);
}

export type Peak3 = readonly [number, number, number]; // [x, gamma, amp]

export function buildPath(
  W: number,
  H: number,
  baseline: number,
  peaks: ReadonlyArray<Peak3>,
  samples = 500
): string {
  let d = '';
  for (let i = 0; i <= samples; i++) {
    const x = (i / samples) * W;
    let y = 0;
    for (const p of peaks) y += lorentzian(x, p[0], p[1], p[2]);
    y = baseline - y;
    d += (i === 0 ? 'M' : 'L') + x.toFixed(2) + ',' + y.toFixed(2) + ' ';
  }
  return d;
}

export type Tone3 = readonly [number, number, number];

export function lerpTone(a: Tone3, b: Tone3, t: number): [number, number, number] {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

export function fmtOklch(arr: readonly [number, number, number], alpha?: number): string {
  return alpha == null
    ? `oklch(${arr[0].toFixed(3)} ${arr[1].toFixed(3)} ${arr[2].toFixed(3)})`
    : `oklch(${arr[0].toFixed(3)} ${arr[1].toFixed(3)} ${arr[2].toFixed(3)} / ${alpha})`;
}
