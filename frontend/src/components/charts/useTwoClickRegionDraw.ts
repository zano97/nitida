import { useEffect, useState } from "react";

/**
 * A range on a chart by clicks on its two ends: a crop, an area without background, a band.
 *
 *   const { pendingStart, handlePointClick } = useTwoClickRegionDraw({
 *     enabled: drawing,
 *     onComplete: (min, max) => …,
 *     onCancel: () => setDrawing(false),
 *   });
 *   <PlotlyChart onCursorClick={handlePointClick} … />
 */
export function useTwoClickRegionDraw({ enabled, onComplete, onCancel }: {
  enabled: boolean;
  onComplete: (min: number, max: number) => void;
  /** Escape. */
  onCancel: () => void;
}) {
  /** The first end, while the second one is awaited. */
  const [pendingStart, setPendingStart] = useState<number | null>(null);

  useEffect(() => {
    if (!enabled) return setPendingStart(null);
    const onKey = (e: KeyboardEvent) => {
      // Not one that has closed a window, like the chart in full screen.
      if (e.key === "Escape" && !e.defaultPrevented) onCancel();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [enabled, onCancel]);

  const handlePointClick = ({ x }: { x: number }) => {
    if (!enabled) return;
    setPendingStart(pendingStart === null ? x : null);
    if (pendingStart !== null) onComplete(Math.min(pendingStart, x), Math.max(pendingStart, x));
  };

  return { pendingStart, handlePointClick };
}
