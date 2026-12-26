/* Colour and axis ranges the user may leave empty, one end at a time. */
import { base64ToBytes } from "@/lib/plotlyExport";
import type { PlotlyJSON } from "@/types/api";

/** [min, max]; null = automatic. */
export type Range = [number | null, number | null];

export const AUTOMATIC: Range = [null, null];

/** Smallest and largest of the values that are there. */
export function span(values: Iterable<number | null>): [number, number] | null {
  let low = Infinity;
  let high = -Infinity;
  for (const value of values) {
    if (value === null || !Number.isFinite(value)) continue;
    low = Math.min(low, value);
    high = Math.max(high, value);
  }
  return low <= high ? [low, high] : null;
}

/** The values a heatmap or a surface shows. */
function shownValues(figure: PlotlyJSON | undefined): ArrayLike<number | null> & Iterable<number | null> {
  const { z } = (figure?.data[0] ?? {}) as { z?: (number | null)[][] | { bdata: string } };
  // Plotly's Python library sends arrays as base64; pixels without a value are NaN in there.
  return !z ? [] : Array.isArray(z) ? z.flat() : new Float64Array(base64ToBytes(z.bdata).buffer);
}

/** Smallest and largest value a heatmap or a surface shows: its automatic colour range. */
export const valueSpan = (figure: PlotlyJSON | undefined) => span(shownValues(figure));

export interface Outliers {
  count: number;
  /** Smallest and largest of the other values. */
  others: [number, number];
}

/**
 * The few values that take up the colours of all the others: further from the median than five
 * standard deviations. These are estimated from the median distance, which outliers do not change.
 * More than one value in twenty is not an outlier but another part of the sample.
 */
export function outliersOf(figure: PlotlyJSON | undefined): Outliers | null {
  const values = Float64Array.from(shownValues(figure), (value) => value ?? NaN).filter(Number.isFinite).sort();
  const middle = values[values.length >> 1];
  const distance = values.map((value) => Math.abs(value - middle)).sort()[values.length >> 1];
  const others = span(values.filter((value) => Math.abs(value - middle) <= 5 * 1.4826 * distance));
  if (!others || others[0] === others[1]) return null;
  const count = values.filter((value) => value < others[0] || value > others[1]).length;
  return count > 0 && count <= values.length / 20 ? { count, others } : null;
}

type Ends = [number | undefined, number | undefined];
const ends = (range: Range, auto: [number, number] | null): Ends => [
  range[0] ?? auto?.[0],
  range[1] ?? auto?.[1],
];
const typed = (range: Range) => range[0] !== null || range[1] !== null;

/** The minimum is not below the maximum, typed or automatic. */
export function isInvalid(range: Range, auto: [number, number] | null = null): boolean {
  const [low, high] = ends(range, auto);
  return typed(range) && low !== undefined && high !== undefined && low >= high;
}

/**
 * Both ends to draw with; null = leave it all automatic. An end left empty becomes the
 * automatic value, because Plotly ignores a colour range that has only one.
 */
export function completeRange(range: Range, auto: [number, number] | null): [number, number] | null {
  const [low, high] = ends(range, auto);
  if (!typed(range) || low === undefined || high === undefined || low >= high) return null;
  return [low, high];
}

/** The figure with some properties of its first trace replaced. */
export function withTrace(figure: PlotlyJSON, change: Record<string, unknown>): PlotlyJSON {
  const [first, ...others] = figure.data;
  return { ...figure, data: [{ ...(first as object), ...change }, ...others] };
}

const AXES = ["x", "y", "z"] as const;
export type AxisRanges = Record<(typeof AXES)[number], [number, number] | null>;

/** The 3D figure with these axis ranges; null = automatic. */
export function withSceneRanges(figure: PlotlyJSON, ranges: AxisRanges): PlotlyJSON {
  const scene = figure.layout.scene as Record<string, object>;
  const changed = AXES.filter((axis) => ranges[axis]).map((axis) => [
    `${axis}axis`, { ...scene[`${axis}axis`], range: ranges[axis] },
  ]);
  return { ...figure, layout: { ...figure.layout, scene: { ...scene, ...Object.fromEntries(changed) } } };
}
