import { Loader2, Play } from "lucide-react";

import { Button } from "@/components/ui/button";
import { enabledPeaks, invalidLimits, peaksOutside } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";

/** Fits the peak table: says what it is about to do, or what is missing. */
export function FitButton({ busy, guide, range, onFit }: {
  busy: boolean;
  /** Point at it: nothing has been fitted yet. */
  guide: boolean;
  /** The part of the spectrum that is fitted. */
  range: [number, number] | undefined;
  onFit: () => void;
}) {
  const peaks = useAppStore((s) => s.peaks);
  const rigid = useAppStore((s) => s.useRigidConstraints);
  const active = enabledPeaks(peaks);
  const wrong = rigid && active.some((p) => invalidLimits(p).length > 0);
  const outside = !!range && peaksOutside({ peaks, useRigidConstraints: rigid }, range).length > 0;
  const missing = wrong ? "Correct the limits in red first"
    : outside ? "Leave out the peaks outside first"
    : peaks.length && !active.length ? "Tick at least one peak" : null;

  return (
    <Button variant="accent" className={guide ? "guide-glow" : undefined} disabled={busy || missing !== null} onClick={onFit}>
      {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
      {busy ? "Fitting…" : missing
        ?? (!peaks.length ? "Find the peaks and fit" : active.length === 1 ? "Fit 1 peak" : `Fit ${active.length} peaks`)}
    </Button>
  );
}
