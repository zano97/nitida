import { AlertTriangle } from "lucide-react";

import { Fold } from "@/components/common/Fold";
import { Button } from "@/components/ui/button";
import { KpiRow } from "@/components/ui/KpiRow";
import { Panel } from "@/components/ui/Panel";
import { limitsText, pixelCount, pixelText, rangeText, SHAPE_NAMES } from "@/components/map/modelText";
import { Notices } from "@/components/map/Notices";
import { peakName, withPeakNames } from "@/components/map/parameterNames";
import { useMapResults } from "@/components/map/useMapResults";
import { formatDuration, formatRSquared } from "@/utils/format";

const QUANTITIES = [["position", "position", " cm⁻¹"], ["fwhm", "FWHM", " cm⁻¹"], ["amplitude", "height", ""]] as const;
/** Failed pixels listed by name; the others are found on the heatmap. */
const LISTED = 12;

/** How the map on screen was made and what to watch out for in it. */
export function MapSummary({ onPixelClick }: { onPixelClick: (point: { x: number; y: number }) => void }) {
  const { run, refitted, peakNames } = useMapResults();
  if (!run) return null;

  const stopped: string[] = [];
  const absent: string[] = [];
  run.limits.forEach((limits, i) => {
    const peak = peakName(i, peakNames);
    const { pixels_at_zero, pixels_off_scale } = limits.amplitude;
    const nowhere = pixels_at_zero + pixels_off_scale;
    if (nowhere > 0) {
      absent.push(`${peak}: no measurable height in ${pixelCount(nowhere)}. Its position and FWHM mean nothing there.`);
    }
    for (const [key, name, unit] of QUANTITIES) {
      const { min, max, user, pixels_at_limit } = limits[key];
      const count = pixels_at_limit - (key === "amplitude" ? pixels_off_scale : 0);
      if (count > 0) {
        stopped.push(`${peak}: the ${name} stopped at ${user ? "your" : "the"} limit `
          + `(${rangeText([min, max], unit)}) in ${pixelCount(count)}.`);
      }
    }
  });
  const sunk = run.baseline_at_limit ?? 0;
  const own = run.own_parameters ?? [];
  const toCheck = [
    own.length > 0 && "your own parameters",
    run.warnings.length > 0 && "the reference spectrum",
    absent.length > 0 && "peaks without a measurable height",
    stopped.length > 0 && "values that stopped at a limit",
    sunk > 0 && "the baseline",
    run.pixels_failed > 0 && "pixels without a fit",
  ].filter(Boolean);
  const listed = run.failed_pixels.slice(0, LISTED);
  const others = run.pixels_failed - listed.length;

  return (
    <Panel title="Result" sub={new Date(run.fitted_at).toLocaleString()} bodyClassName="space-y-4">
      <KpiRow kpis={[
        { label: "Pixels fitted", value: run.pixels_fitted, unit: `of ${run.pixels}` },
        { label: "Median R²", value: formatRSquared(run.r_squared_median) },
        { label: "Lowest R²", value: formatRSquared(run.r_squared_min) },
        { label: "Time", value: formatDuration(run.seconds) },
        { label: "Refitted by hand", value: refitted },
      ]} />
      <p className="text-xs text-muted-foreground">
        {run.spec.num_peaks} {SHAPE_NAMES[run.spec.peak_shape]} {run.spec.num_peaks === 1 ? "peak" : "peaks"},{" "}
        {limitsText(run.spec)}. {run.engine}.
      </p>

      {toCheck.length > 0 && (
        <Fold title={
          <>
            <AlertTriangle className="mr-1.5 inline h-3.5 w-3.5 align-[-2px]" style={{ color: "var(--viz-warn)" }} />
            To check: {toCheck.join(", ")}
          </>
        }>
          <Notices about="Your own parameters:" lines={own} />
          <Notices about={`Reference spectrum, fitted first (${pixelText(run.reference.x, run.reference.y)}):`}
            lines={run.warnings.map((line) => withPeakNames(line, peakNames))} />
          <Notices lines={[...absent, ...stopped]} />
          {absent.length > 0 && (
            <p className="text-xs text-muted-foreground">
              The figures can leave out the pixels where a peak is not above the noise: there is a box for it under
              their parameter.
            </p>
          )}
          {stopped.length > 0 && (
            <p className="text-xs text-muted-foreground">
              Where a value stopped at a limit, the true one may lie outside. Widen the limit on the Fit page and run
              the map again, or click the pixels on the heatmap to check them.
            </p>
          )}

          <Notices lines={sunk > 0 ? [
            `The baseline went down to its limit, far below the spectrum, in ${pixelCount(sunk)}: the height and the `
            + "FWHM of wide peaks are not measured there. Use fewer peaks or a wider crop.",
          ] : []} />

          {run.pixels_failed > 0 && (
            <div className="space-y-2 text-sm">
              <p>
                <strong>{pixelCount(run.pixels_failed)} without a fit</strong>: empty in the map and in the exported
                tables.
              </p>
              <ul className="list-disc space-y-0.5 pl-5 text-xs text-muted-foreground">
                {Object.entries(run.failure_reasons).map(([reason, n]) => (
                  <li key={reason}>{pixelCount(n)}: {reason}</li>
                ))}
              </ul>
              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                {listed.map(([x, y]) => (
                  <Button key={`${x},${y}`} size="xs" variant="outline" onClick={() => onPixelClick({ x, y })}
                    title="Show its spectrum and fit it by hand">
                    {pixelText(x, y)}
                  </Button>
                ))}
                {others > 0 && (
                  <span className="text-muted-foreground">
                    and {others} more: click the empty cells of the heatmap
                  </span>
                )}
              </div>
            </div>
          )}
        </Fold>
      )}
    </Panel>
  );
}
