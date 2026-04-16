import type { PeakShape } from "@/types/api";

/**
 * Convert a user-level peak description (amplitude, position, FWHM-in-cm⁻¹)
 * into the 4 popt slots expected by the backend for the given shape.
 *
 * Slot semantics (mirror the docstring at the top of `backend/core/fitting.py`):
 *   - Lorentzian : (amp, center, γ = FWHM/2, 0)
 *   - Gaussian   : (amp, center, σ = FWHM / (2·√(2·ln 2)), 0)
 *   - Voigt      : (amp, center, FWHM, η ∈ [0,1])
 *
 * For Voigt we seed η at 0.5 (neutral mixing) instead of 0 so the solver
 * doesn't start pinned to a bound.
 */
export function peakSeedForShape(
  shape: PeakShape,
  amplitude: number,
  position: number,
  fwhmLikeCm1: number,
): [number, number, number, number] {
  if (shape === "gaussian") {
    const sigma = fwhmLikeCm1 / (2 * Math.sqrt(2 * Math.log(2)));
    return [amplitude, position, sigma, 0];
  }
  if (shape === "voigt") {
    return [amplitude, position, fwhmLikeCm1, 0.5];
  }
  // Lorentzian (default)
  return [amplitude, position, fwhmLikeCm1 / 2, 0];
}

/**
 * Build an `initial_params` array (4N + 1) for a list of peaks.
 * The trailing float is the global baseline; leave it 0 for background-
 * subtracted spectra.
 */
export function buildInitialParams(
  shape: PeakShape,
  peaks: Array<{ amplitude: number; position: number; width: number }>,
  globalBaseline = 0,
): number[] {
  const out: number[] = [];
  for (const p of peaks) {
    out.push(...peakSeedForShape(shape, p.amplitude, p.position, p.width));
  }
  out.push(globalBaseline);
  return out;
}
