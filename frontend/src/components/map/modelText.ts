/* The model and the pixels of a map in words. */
import type { FitMethod, FitSpec, PeakModel, PeakShape } from "@/types/api";

export const SHAPE_NAMES: Record<PeakShape, string> = {
  lorentzian: "Lorentzian", gaussian: "Gaussian", voigt: "Pseudo-Voigt",
};
export const ENGINE_NAMES: Record<FitMethod, string> = { lmfit: "Enhanced", curve_fit: "Standard" };

/** At most `digits` decimals, without the zeros at the end. */
export const plain = (value: number, digits = 2) => String(Number(value.toFixed(digits)));

/** A fitted value or a limit: two decimals, but three digits below 1. All the heights of a
 *  normalised spectrum may be smaller than 0.01. */
export const valueText = (value: number) =>
  Math.abs(value) < 1 ? String(Number(value.toPrecision(3))) : plain(value);

export const pixelCount = (n: number) => (n === 1 ? "1 pixel" : `${n} pixels`);

/** Coordinates in μm. */
export const pixelText = (x: number, y: number) => `x ${plain(x, 3)}, y ${plain(y, 3)}`;

/** A spectrum without coordinates: its number, counted from 0, and its name if the file has names. */
export const spectrumText = (number: number, names?: string[] | null) =>
  [`#${number}`, names?.[number]].filter(Boolean).join(" · ");

/** "373 to 393 cm⁻¹"; null = that end is open. */
export function rangeText([min, max]: [number | null, number | null], unit = ""): string {
  if (min !== null && max !== null) return `${valueText(min)} to ${valueText(max)}${unit}`;
  if (max !== null) return `at most ${valueText(max)}${unit}`;
  return min === null ? "free" : `at least ${valueText(min)}${unit}`;
}

/** How far the peaks may go from where they start. */
export function limitsText(model: PeakModel | FitSpec): string {
  if (model.use_rigid_constraints) return "rigid limits";
  return model.max_shift == null ? "automatic limits" : `each peak may move ± ${plain(model.max_shift)} cm⁻¹`;
}
