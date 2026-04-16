import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Shared two-click-on-chart region-drawing hook.
 *
 * Used by /background (exclusion regions) and the multivariate Custom Bin
 * Drawer. Centralizes the drawMode/pendingStart state machine, escape-to-
 * cancel, and callback shape so both callers stay in sync.
 *
 * Usage:
 *   const draw = useTwoClickRegionDraw({
 *     enabled: drawMode,
 *     onComplete: (min, max) => addRegion([min, max]),
 *     onCancel: () => setDrawMode(false),
 *   });
 *   <PlotlyChart onPointClick={draw.handlePointClick} ... />
 *   (draw.pendingStart is rendered as the dashed marker)
 */
export interface TwoClickRegionState {
  /** Pass to <PlotlyChart onPointClick>. Ignored when `enabled` is false. */
  handlePointClick: (pt: { x: number; y: number }) => void;
  /** X of the first click while waiting for the second. null when idle. */
  pendingStart: number | null;
  /** Programmatically clear any in-progress draw (e.g. on tab switch). */
  reset: () => void;
}

export function useTwoClickRegionDraw(opts: {
  enabled: boolean;
  onComplete: (min: number, max: number) => void;
  onCancel?: () => void;
  /** If true, pressing Escape while drawing calls onCancel() + reset. */
  cancelOnEscape?: boolean;
}): TwoClickRegionState {
  const { enabled, onComplete, onCancel, cancelOnEscape = true } = opts;

  const [pendingStart, setPendingStart] = useState<number | null>(null);
  const enabledRef = useRef(enabled);
  const pendingRef = useRef(pendingStart);
  enabledRef.current = enabled;
  pendingRef.current = pendingStart;

  const reset = useCallback(() => setPendingStart(null), []);

  // Clear pending state when the parent flips enabled off.
  useEffect(() => {
    if (!enabled) setPendingStart(null);
  }, [enabled]);

  // Escape handler.
  useEffect(() => {
    if (!enabled || !cancelOnEscape) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        setPendingStart(null);
        onCancel?.();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [enabled, cancelOnEscape, onCancel]);

  const handlePointClick = useCallback((pt: { x: number; y: number }) => {
    if (!enabledRef.current) return;
    const x = pt.x;
    if (pendingRef.current === null) {
      setPendingStart(x);
    } else {
      const lo = Math.min(pendingRef.current, x);
      const hi = Math.max(pendingRef.current, x);
      onComplete(lo, hi);
      setPendingStart(null);
    }
  }, [onComplete]);

  return { handlePointClick, pendingStart, reset };
}
