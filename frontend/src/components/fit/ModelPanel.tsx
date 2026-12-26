import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Loader2, Scale } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Panel } from "@/components/ui/Panel";
import { Segmented } from "@/components/ui/Segmented";
import { compareFits } from "@/api/fitting";
import { buildPeakModel } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import { formatRSquared } from "@/utils/format";
import type { FitMethod, PeakShape } from "@/types/api";

const SHAPES: { value: PeakShape; label: string; hint: string }[] = [
  { value: "lorentzian", label: "Lorentzian", hint: "The natural line shape: the usual choice for crystals." },
  { value: "gaussian", label: "Gaussian", hint: "Lower wings: for peaks broadened by disorder or by the instrument." },
  { value: "voigt", label: "Pseudo-Voigt", hint: "A mix of the two. Each peak gets its own share, fitted with the rest." },
];

const ENGINES: { value: FitMethod; label: string; hint: string }[] = [
  { value: "lmfit", label: "Enhanced", hint: "Tries many starting points and keeps the best fit." },
  { value: "curve_fit", label: "Standard", hint: "One start, from the peak table. Faster on large maps." },
];

/** Line shape and fitting engine: used by the single fit and by the map, if there is one. */
export function ModelPanel({ lmfitAvailable, forMap }: { lmfitAvailable: boolean; forMap: boolean }) {
  const shape = useAppStore((s) => s.peakShape);
  const method = useAppStore((s) => s.fitMethod);
  const { setPeakShape, setFitMethod } = useAppStore.getState();
  // The comparison is of the table and the spectrum as they were: any later change makes it old.
  const key = useAppStore((s) => JSON.stringify([
    { ...buildPeakModel(s), method: null }, s.sampleCoords, s.cropRange, s.backgroundParams, s.excludedRegions, s.cosmicRayRemoval,
  ]));
  const hasPeaks = useAppStore((s) => s.peaks.some((p) => p.enabled));
  const [compared, setCompared] = useState("");
  const compare = useMutation({
    mutationFn: () => compareFits(buildPeakModel(useAppStore.getState())),
    onMutate: () => setCompared(key),
  });

  return (
    <Panel title="Model" sub={forMap ? "Also used by the map" : undefined} bodyClassName="space-y-4">
      <div className="space-y-1.5">
        <span className="text-xs font-medium">Peak shape</span>
        <Segmented fullWidth value={shape} options={SHAPES} onChange={setPeakShape} />
        <p className="text-xs text-muted-foreground">{SHAPES.find((s) => s.value === shape)?.hint}</p>
      </div>
      <div className="space-y-1.5">
        <span className="text-xs font-medium">Fitting engine</span>
        <Segmented fullWidth value={method} onChange={setFitMethod}
          options={ENGINES.map((e) => ({ ...e, disabled: e.value === "lmfit" && !lmfitAvailable }))} />
        <p className="text-xs text-muted-foreground">{ENGINES.find((e) => e.value === method)?.hint}</p>
      </div>
      {lmfitAvailable && (
        <div className="space-y-2">
          <Button size="sm" variant="outline" className="w-full" disabled={!hasPeaks || compare.isPending}
            onClick={() => compare.mutate()} title="Fits this spectrum with both engines. The current fit stays as it is.">
            {compare.isPending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Scale className="h-3.5 w-3.5" />}
            Compare the two engines
          </Button>
          {compare.data && compared === key && (
            <table className="mono w-full text-xs">
              <thead style={{ color: "var(--ink-muted)" }}>
                <tr>
                  <th className="text-left font-normal">Engine</th>
                  <th className="text-right font-normal">R²</th>
                  <th className="text-right font-normal">RMS error</th>
                  <th className="text-right font-normal">Time</th>
                </tr>
              </thead>
              <tbody>
                {ENGINES.map(({ value, label }) => {
                  const result = compare.data[value];
                  return result && (
                    <tr key={value}>
                      <td>{label}</td>
                      <td className="text-right">{formatRSquared(result.r_squared, 5)}</td>
                      <td className="text-right">{result.rmse.toPrecision(4)}</td>
                      <td className="text-right">{(result.time * 1000).toFixed(0)} ms</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      )}
    </Panel>
  );
}
