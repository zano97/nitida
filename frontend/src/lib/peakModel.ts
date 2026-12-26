/* The peak table of the Fit page: the one place where peaks, their start values and
 * their limits live. The fit, its preview, the map and the presets are all built from
 * it here, so what is shown is what is sent. Every width is a FWHM, in cm⁻¹. */
import type {
  FitMethod,
  FitResultResponse,
  FitSettings,
  FitSpec,
  LimitName,
  LimitPair,
  MapRunInfo,
  PeakLimits,
  PeakModel,
  PeakShape,
} from "@/types/api";

export const MAX_PEAKS = 30;
export const LIMIT_NAMES: LimitName[] = ["position", "width", "amplitude"];

export interface PeakRow {
  id: string;
  /** false = kept in the table but left out of the fit. */
  enabled: boolean;
  position: number;
  width: number;
  /** Used in the legend, the exports and the presets. */
  label: string;
  /** The ends the user typed; null follows the start value. Used with rigid limits only. */
  limits: Record<LimitName, LimitPair>;
}

export type PeakSeed = Pick<PeakRow, "position"> &
  Partial<Omit<PeakRow, "id" | "position" | "limits">> & { limits?: PeakLimits | null };

/** The part of the app store that decides a fit. */
export interface FitModelState {
  peaks: PeakRow[];
  fitMethod: FitMethod;
  peakShape: PeakShape;
  useRigidConstraints: boolean;
  /** How far (± cm⁻¹) a peak without limits may move; null = automatic. */
  maxShift: number | null;
}

/** The store fields a preset saves on top of `FitModelState`. */
export interface DetectionState {
  /** 0 to 1: the smallest peak, as a fraction of the tallest. */
  peakSensitivity: number;
  minPeakWidth: number;
  /** Exactly this many peaks; null = as many as the sensitivity finds. */
  detectCount: number | null;
}

const OPEN: LimitPair = [null, null];
const round = (value: number) => Math.round(value * 100) / 100;

export function makePeak({ position, width = 10, label = "", enabled = true, limits }: PeakSeed): PeakRow {
  return {
    id: Date.now().toString(36) + Math.random().toString(36).slice(2, 9),
    enabled,
    position: round(position),
    width: Math.max(0.01, round(width)),
    label,
    limits: { amplitude: OPEN, position: OPEN, width: OPEN, ...limits },
  };
}

export const enabledPeaks = (peaks: PeakRow[]) => peaks.filter((p) => p.enabled);

/** FWHM to propose for a peak placed by hand: the typical one of the table. */
export function typicalWidth(peaks: PeakRow[]): number {
  const widths = peaks.map((p) => p.width).sort((a, b) => a - b);
  return widths.length ? widths[Math.floor(widths.length / 2)] : 10;
}

/** The same for a click on the spectrum, `reach` cm⁻¹ precise: the FWHM of the narrowest of its bands that is there. */
export function widthAt(position: number, reach: number, bands: { position: number; width: number }[], peaks: PeakRow[]): number {
  const there = bands.filter((band) => Math.abs(band.position - position) <= Math.max(reach, band.width / 5));
  return there.length ? Math.min(...there.map((band) => band.width)) : typicalWidth(peaks);
}

/**
 * The limits a rigid fit uses for `peak`. An end left empty follows the start value:
 * position ± 10 cm⁻¹ (up to the next whole number), FWHM from half to twice. The height is only limited where the user
 * typed a number, because a cap read off one spectrum would cut the brighter map pixels.
 */
export function rigidLimits(peak: PeakRow): Record<LimitName, LimitPair> {
  const fill = (
    [low, high]: LimitPair,
    start: number,
    below: (v: number) => number,
    above: (v: number) => number,
  ): LimitPair => {
    const base = Math.min(Math.max(start, low ?? -Infinity), high ?? Infinity);
    return [low ?? below(base), high ?? above(base)];
  };
  const short = (v: number) => Number(v.toPrecision(3)); // 104.94 does not fit in its field, and says no more
  return {
    amplitude: peak.limits.amplitude,
    position: fill(peak.limits.position, peak.position, (v) => Math.floor(v - 10), (v) => Math.ceil(v + 10)),
    width: fill(peak.limits.width, peak.width, (v) => short(v / 2), (v) => short(v * 2)),
  };
}

/** The quantities whose typed minimum is above the typed maximum. */
export function invalidLimits(peak: PeakRow): LimitName[] {
  return LIMIT_NAMES.filter((name) => {
    const [low, high] = peak.limits[name];
    return low !== null && high !== null && low > high;
  });
}

/** The part of the spectrum that is fitted: what was measured, within the crop. */
export const fittedRange = (measured: [number, number] | undefined, [min, max]: [number | null, number | null]) =>
  measured && ([Math.max(measured[0], min ?? -Infinity), Math.min(measured[1], max ?? Infinity)] as [number, number]);

/** The peaks that cannot be fitted on this part of the spectrum: the server refuses them. Rounded to two decimals, a
 *  peak at the very edge may be a little outside. */
export function peaksOutside(
  { peaks, useRigidConstraints }: Pick<FitModelState, "peaks" | "useRigidConstraints">,
  [low, high]: [number, number],
): PeakRow[] {
  return enabledPeaks(peaks).filter((peak) => {
    const [from, to] = useRigidConstraints ? rigidLimits(peak).position : [peak.position, peak.position];
    return to! < low - 0.01 || from! > high + 0.01;
  });
}

/** What to send to fit exactly the enabled rows of the table. */
export function buildPeakModel(s: FitModelState): PeakModel {
  const rows = enabledPeaks(s.peaks);
  const limitsOf = (row: PeakRow): PeakLimits => {
    const { amplitude, ...others } = rigidLimits(row);
    return amplitude[0] === null && amplitude[1] === null ? others : { amplitude, ...others };
  };
  return {
    num_peaks: rows.length,
    method: s.fitMethod,
    peak_shape: s.peakShape,
    peaks: rows.map((row) => ({
      position: row.position,
      width: row.width,
      ...(row.label.trim() ? { assignment: row.label.trim() } : {}),
    })),
    ...(s.useRigidConstraints
      ? {
          use_rigid_constraints: true,
          rigid_constraints: Object.fromEntries(rows.map((row, i) => [String(i), limitsOf(row)])),
        }
      : { max_shift: s.maxShift }),
  };
}

/** The table as a preset stores it: every row, and only the limits the user typed. */
export function buildFitSettings(s: FitModelState & DetectionState): FitSettings {
  return {
    method: s.fitMethod,
    peak_shape: s.peakShape,
    num_peaks: s.detectCount,
    max_shift: s.maxShift,
    use_rigid_constraints: s.useRigidConstraints,
    detection: { prominence: s.peakSensitivity, width: s.minPeakWidth },
    peaks: s.peaks.map((row) => ({
      position: row.position,
      width: row.width,
      enabled: row.enabled,
      label: row.label.trim() || null,
      limits: Object.fromEntries(
        LIMIT_NAMES.filter((name) => row.limits[name].some((end) => end !== null)).map((name) => [
          name,
          row.limits[name],
        ]),
      ),
    })),
  };
}

/** The store fields a preset sets. A preset without peaks leaves the table as it is. */
export function fromFitSettings(fit: Partial<FitSettings>): Partial<FitModelState & DetectionState> {
  const { method, peak_shape, use_rigid_constraints, detection, peaks } = fit;
  return {
    ...(method && { fitMethod: method }),
    ...(peak_shape && { peakShape: peak_shape }),
    ...(use_rigid_constraints !== undefined && { useRigidConstraints: use_rigid_constraints }),
    ...("max_shift" in fit && { maxShift: fit.max_shift ?? null }),
    ...(detection && { peakSensitivity: detection.prominence, minPeakWidth: detection.width }),
    ...("num_peaks" in fit && { detectCount: fit.num_peaks ?? null }),
    ...(peaks?.length && { peaks: peaks.map((p) => makePeak({ ...p, label: p.label ?? "" })) }),
  };
}

/** Which rows the stored fit was made from, in the order of its peaks. */
export interface LastFit {
  ids: string[];
  fittedAt: string | null;
}

/**
 * The row of each fitted peak, as it is now. One that was given to another peak meanwhile is not taken: it
 * starts neither where the fit of this peak started nor where it ended.
 */
function rowsOf(ids: string[], spec: FitSpec, found: { position: number }[], peaks: PeakRow[]): (PeakRow | undefined)[] {
  return found.map(({ position }, i) => {
    const start = spec.peaks[i];
    const places = start ? [start.position, position] : [position];
    const row = peaks.find(({ id }) => id === ids[i]);
    return row && places.some((at) => Math.abs(row.position - at) <= Math.max(10, start?.width ?? 0)) ? row : undefined;
  });
}

function rowsOfFit(fit: FitResultResponse, last: LastFit, peaks: PeakRow[]): (PeakRow | undefined)[] {
  const { fitted_at, rows } = fit.fit_context;
  return rowsOf(fitted_at === last.fittedAt ? last.ids : (rows ?? []), fit.spec, fit.peaks, peaks);
}

/** The label a peak has in the table now, else the one it was fitted with. */
const namesOf = (rows: (PeakRow | undefined)[], spec: FitSpec) =>
  rows.map((row, i) => (row?.label ?? spec.labels[i] ?? "").trim());

export const fitPeakNames = (fit: FitResultResponse, last: LastFit, peaks: PeakRow[]): string[] =>
  namesOf(rowsOfFit(fit, last, peaks), fit.spec);

export const mapPeakNames = ({ spec, rows, reference }: MapRunInfo, peaks: PeakRow[]): string[] =>
  namesOf(rowsOf(rows ?? [], spec, reference.peaks, peaks), spec);

/** The table with the fitted positions and widths as the new start values. */
export function adoptFit(fit: FitResultResponse, last: LastFit, peaks: PeakRow[]): PeakRow[] {
  const rows = rowsOfFit(fit, last, peaks);
  if (!rows.some(Boolean)) {
    return fit.peaks.map((p, i) =>
      makePeak({
        position: p.position,
        width: p.fwhm,
        label: fit.spec.labels[i] ?? "",
        limits: fit.spec.rigid_constraints[String(i)],
      }),
    );
  }
  return peaks.map((row) => {
    const i = rows.indexOf(row);
    return i < 0 ? row : { ...row, position: round(fit.peaks[i].position), width: round(fit.peaks[i].fwhm) };
  });
}

/** Would fitting the table again ask for something else than the stored fit did? */
export function differsFromFit(model: PeakModel, spec: FitSpec): boolean {
  const key = (m: PeakModel | FitSpec) =>
    JSON.stringify([
      m.method,
      m.peak_shape,
      m.max_shift ?? null,
      (m.peaks ?? []).map((p, i) => [
        p.position,
        p.width,
        m.use_rigid_constraints
          ? LIMIT_NAMES.map((name) => m.rigid_constraints?.[String(i)]?.[name] ?? OPEN)
          : null,
      ]),
    ]);
  return key(model) !== key(spec);
}

/* The colours the server draws the peaks with when the user picked none (Okabe-Ito first). */
const DEFAULT_COLORS = [
  "#0072b2", "#e69f00", "#56b4e9", "#cc79a7", "#d55e00",
  "#009e73", "#f0e442", "#646464", "#b478c8", "#00b4b4",
];

/** Colour of the peak with this index among the fitted ones, everywhere in the app. */
export function peakColor(index: number, custom: string[]): string {
  return custom[index] || DEFAULT_COLORS[index % DEFAULT_COLORS.length];
}

/** Black or white: what can be read on this colour (#rrggbb). */
export function inkOn(color: string): string {
  const [red, green, blue] = [1, 3, 5].map((at) => (parseInt(color.slice(at, at + 2), 16) / 255) ** 2.2);
  return 0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.18 ? "#000" : "#fff";
}
