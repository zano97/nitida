import { AlertTriangle } from "lucide-react";

import { Button } from "@/components/ui/button";
import { enabledPeaks, peaksOutside } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";

/** The peaks of the table that cannot be fitted, because the crop leaves them out, and a button that does the same. */
export function OutsidePeaks({ range }: { range: [number, number] | undefined }) {
  const peaks = useAppStore((s) => s.peaks);
  const rigid = useAppStore((s) => s.useRigidConstraints);
  const outside = range ? peaksOutside({ peaks, useRigidConstraints: rigid }, range) : [];
  if (!range || !outside.length) return null;
  const active = enabledPeaks(peaks);
  const numbers = outside.map((p) => active.indexOf(p) + 1).join(", ");
  return (
    <div className="flex items-center gap-2 rounded-md border px-3 py-2 text-xs"
      style={{ borderColor: "var(--viz-warn)", background: "color-mix(in oklch, var(--viz-warn) 10%, transparent)" }}>
      <AlertTriangle className="h-3.5 w-3.5 shrink-0" style={{ color: "var(--viz-warn)" }} />
      <span className="min-w-0 flex-1">
        {outside.length === 1 ? `Peak ${numbers} is` : outside.length > 2 && outside.length === active.length ? `All ${active.length} peaks are` : `Peaks ${numbers} are`}
        {" "}outside the part of the spectrum that is fitted
        ({range.map((v) => Number(v.toFixed(1))).join("–")} cm⁻¹).
      </span>
      <Button size="sm" variant="outline" title="Take the tick away: the rows stay in the table of the Fit page"
        onClick={() => useAppStore.getState().setPeaks(peaks.map((p) => (outside.includes(p) ? { ...p, enabled: false } : p)))}>
        Leave {outside.length === 1 ? "it" : "them"} out
      </Button>
    </div>
  );
}
