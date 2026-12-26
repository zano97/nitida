import { useMemo, useState } from "react";
import { Content as DialogBox } from "@radix-ui/react-dialog";
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2, RefreshCw, Undo2, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Dialog, DialogClose, DialogOverlay, DialogPortal, DialogTitle } from "@/components/ui/dialog";
import { Segmented } from "@/components/ui/Segmented";
import { Switch } from "@/components/ui/switch";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { pixelText, plain, rangeText, valueText } from "@/components/map/modelText";
import { Notices } from "@/components/map/Notices";
import { peakName, withPeakNames } from "@/components/map/parameterNames";
import { refreshMap, useMapResults } from "@/components/map/useMapResults";
import { getPointParams, refitPoint, revertPoint } from "@/api/map";
import { getFittedSpectrumPlot } from "@/api/visualization";
import { useMapJob } from "@/hooks/useMapJob";
import { peakColor } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import { formatRSquared } from "@/utils/format";
import type { LimitName, PlotlyJSON, RefitPointRequest } from "@/types/api";

type View = "fitted" | "processed" | "original";
const VIEWS: { value: View; label: string }[] = [
  { value: "fitted", label: "Fit" },
  { value: "processed", label: "Processed" },
  { value: "original", label: "Original" },
];

/** Where a peak starts. The height is not here: the fit finds it by itself. */
interface Start {
  position: number;
  width: number;
}

const round = (value: number) => Math.round(value * 100) / 100;
const quality = (rSquared: number | null | undefined) => (rSquared == null ? "no fit" : `R² ${formatRSquared(rSquared)}`);
/** The click was on another column or row than the pixel that the server found nearest to it. */
const isElsewhere = (positions: number[], clicked: number, found: number) =>
  positions.some((position) => Math.abs(position - clicked) < Math.abs(found - clicked) - 1e-6);

/** One pixel of the map: its spectrum, its fit, and the fit made again by hand. */
export function RefitSheet({ point, onClose }: { point: { x: number; y: number }; onClose: () => void }) {
  const qc = useQueryClient();
  const { running } = useMapJob();
  const { results, run, peakNames } = useMapResults();
  const custom = useAppStore((s) => s.peakColors);
  const { data: pixel, isError } = useQuery({
    queryKey: ["map", "pixel", point.x, point.y],
    queryFn: () => getPointParams(point.x, point.y),
  });

  const [view, setView] = useState<View>("fitted");
  const [typed, setTyped] = useState<Record<number, Partial<Start>>>({});
  const [switched, setSwitched] = useState<boolean | null>(null);

  const refit = useMutation({
    mutationFn: (body: RefitPointRequest) => refitPoint(body),
    onSuccess: (result) => {
      setView("fitted");
      return refreshMap(qc, result.map_results_version);
    },
  });
  const restore = useMutation({
    mutationFn: ({ x, y }: { x: number; y: number }) => revertPoint(x, y),
    onSuccess: (result) => {
      setTyped({});
      setSwitched(null);
      refit.reset();
      return refreshMap(qc, result.map_results_version);
    },
  });

  if (!results || !run) return null;
  const { spec, reference } = run;
  const notMeasured = pixel && (isElsewhere(results.x_values, point.x, pixel.x) || isElsewhere(results.y_values, point.y, pixel.y));
  // Without a fit of its own, a pixel starts from the peaks of the reference pixel.
  const from = pixel ? (pixel.fitted ? pixel.peaks : pixel.reference) : [];
  const start = from.map((p, i): Start => ({ position: round(p.position), width: round(p.fwhm), ...typed[i] }));

  // As this pixel was fitted last, until the user says otherwise.
  const ignoreLimits = switched ?? !!pixel?.without_limits;
  // Rounded like the start: a value that stopped at 383.0049 starts from 383, not outside.
  const isOutside = (i: number, name: keyof Start, value: number) => {
    const [low, high] = (spec.use_rigid_constraints && spec.rigid_constraints?.[String(i)]?.[name]) || [null, null];
    return (low !== null && value < round(low)) || (high !== null && value > round(high));
  };
  const hasLimits = spec.use_rigid_constraints || spec.max_shift !== null;
  const rigid = spec.use_rigid_constraints && !ignoreLimits ? spec.rigid_constraints : undefined;

  const busy = refit.isPending || restore.isPending;
  const runRefit = ({ x, y }: { x: number; y: number }) =>
    refit.mutate({
      // The peak shape and the number of peaks of one map cannot differ from pixel to pixel.
      x, y, num_peaks: spec.num_peaks, method: spec.method, peak_shape: spec.peak_shape, peaks: start,
      ...(rigid ? { use_rigid_constraints: true, rigid_constraints: rigid }
        : { max_shift: ignoreLimits ? null : spec.max_shift }),
    });

  const limitNote = (i: number, name: LimitName, wrong = false) => {
    const pair = rigid?.[String(i)]?.[name];
    return pair && (
      <span className="mt-0.5 block" style={{ fontSize: "var(--fs-xxs)", color: wrong ? "var(--viz-err)" : "var(--ink-muted)" }}>
        {wrong ? "outside " : ""}{rangeText(pair)}
      </span>
    );
  };
  const startField = (i: number, name: keyof Start, what: string) => {
    const value = start[i][name];
    const wrong = !ignoreLimits && isOutside(i, name, value);
    return (
      <td className="py-1.5 pl-3 align-top">
        <NumberInput dense className="w-24" value={value} min={name === "width" ? 0.01 : undefined}
          step={name === "width" ? 0.5 : 1} disabled={busy}
          aria-label={`Start ${what} of ${peakName(i, peakNames)}`} aria-invalid={wrong}
          style={wrong ? { borderColor: "var(--viz-err)" } : undefined}
          onChange={(v) => setTyped((old) => ({ ...old, [i]: { ...old[i], [name]: v } }))} />
        {limitNote(i, name, wrong)}
      </td>
    );
  };

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogPortal>
        <DialogOverlay className="bg-black/30 backdrop-blur-none" />
        {/* The spectrum and the peaks scroll between the title and the buttons, which stay in place. */}
        <DialogBox aria-describedby={undefined}
          className="fixed inset-0 z-50 m-auto flex h-fit max-h-[92vh] w-[calc(100vw-2rem)] max-w-3xl flex-col rounded-xl border bg-background shadow-2xl animate-zoom-in">
          <div className="flex items-start justify-between gap-4 border-b px-6 py-4">
            <div>
              <DialogTitle>Pixel {pixel ? pixelText(pixel.x, pixel.y) : ""}</DialogTitle>
              {pixel && (
                <p className="num text-sm text-muted-foreground">
                  {pixel.refitted
                    ? `${quality(pixel.original?.r_squared)} in the map → ${quality(pixel.r_squared)} refitted by hand`
                    : quality(pixel.r_squared)}
                </p>
              )}
            </div>
            <DialogClose asChild>
              <Button size="icon" variant="ghost" aria-label="Close"><X className="h-4 w-4" /></Button>
            </DialogClose>
          </div>

          <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-6 py-4">
            <Segmented value={view} options={VIEWS} onChange={setView} />
            <PixelChart point={point} view={view} numPeaks={spec.num_peaks} peakNames={peakNames} custom={custom} />

            {isError && <Notices lines={["This pixel could not be read. Close the sheet and click the pixel again."]} />}
            {pixel && (
              <>
                {notMeasured && (
                  <Notices lines={[`Nothing was measured at ${pixelText(point.x, point.y)}. This is the pixel nearest to it.`]} />
                )}
                {!pixel.fitted && (
                  <>
                    <Notices lines={[`No fit for this pixel: ${pixel.reason}`]} />
                    <p className="text-xs text-muted-foreground">
                      The start values below are the peaks of the reference pixel ({pixelText(reference.x, reference.y)}).
                      Change them if the peaks are elsewhere here.
                    </p>
                  </>
                )}
                <div className="overflow-x-auto">
                  <table className="w-full whitespace-nowrap text-sm">
                    <thead className="mono border-b" style={{ fontSize: "var(--fs-xxs)", color: "var(--ink-muted)" }}>
                      <tr>
                        <th className="pb-2 text-left font-normal">Peak</th>
                        <th className="pb-2 pl-3 text-right font-normal">Position (cm⁻¹)</th>
                        <th className="pb-2 pl-3 text-right font-normal">FWHM (cm⁻¹)</th>
                        <th className="pb-2 pl-3 text-right font-normal">Height</th>
                        <th className="pb-2 pl-3 text-left font-normal">Start position</th>
                        <th className="pb-2 pl-3 text-left font-normal">Start FWHM</th>
                      </tr>
                    </thead>
                    <tbody className="mono text-xs">
                      {start.map((_, i) => (
                        <tr key={i} className="border-b border-border/40 last:border-b-0">
                          <td className="py-2.5 align-top font-sans">
                            <span className="mr-2 inline-block h-2.5 w-2.5 rounded-sm" style={{ background: peakColor(i, custom) }} />
                            {peakName(i, peakNames)}
                          </td>
                          {(["position", "fwhm", "amplitude"] as const).map((quantity) => {
                            const stopped = pixel.peaks[i]?.at_limit.includes(quantity);
                            return (
                              <td key={quantity} className="py-2.5 pl-3 text-right align-top"
                                title={stopped ? "Stopped at one of its limits" : undefined}
                                style={stopped ? { color: "var(--viz-err)" } : undefined}>
                                {pixel.fitted ? valueText(pixel.peaks[i][quantity]) : "—"}
                                {stopped && <span className="ml-1" style={{ fontSize: "var(--fs-xxs)" }}>at limit</span>}
                                {quantity === "amplitude" && limitNote(i, "amplitude")}
                              </td>
                            );
                          })}
                          {startField(i, "position", "position")}
                          {startField(i, "width", "FWHM")}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="flex items-center justify-between gap-4 text-xs text-muted-foreground">
                  <span>
                    {!hasLimits || ignoreLimits
                      ? "The limits are automatic, around the start values."
                      : rigid ? "The limits of the map apply: they are written under the values."
                      : `The limit of the map applies: each peak may move ± ${plain(spec.max_shift ?? 0)} cm⁻¹ from its start position.`}
                  </span>
                  {hasLimits && (
                    <label className="flex shrink-0 cursor-pointer items-center gap-2 text-foreground">
                      Ignore the limits for this pixel
                      <Switch checked={ignoreLimits} onCheckedChange={setSwitched} disabled={busy} />
                    </label>
                  )}
                </div>

                <Notices lines={(refit.data ?? pixel).warnings.map((line) => withPeakNames(line, peakNames))} />
              </>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-end gap-2 border-t px-6 py-3">
            {running && (
              <span className="mr-auto text-xs text-muted-foreground">
                A map is running and will replace this pixel. Wait for it, then refit.
              </span>
            )}
            {pixel?.refitted && (
              <Button variant="outline" onClick={() => restore.mutate(pixel)} disabled={busy || running}>
                {restore.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Undo2 className="h-4 w-4" />}
                Restore the value of the map
              </Button>
            )}
            <Button variant="accent" onClick={() => pixel && runRefit(pixel)} disabled={!pixel || busy || running}>
              {refit.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCw className="h-4 w-4" />}
              Refit this pixel
            </Button>
          </div>
        </DialogBox>
      </DialogPortal>
    </Dialog>
  );
}

interface PixelTrace {
  name?: string;
  line?: object;
  meta?: { role?: string; peak?: number };
}

/** The spectrum of the pixel, with the peaks named and coloured as everywhere else. */
function PixelChart({ point, view, numPeaks, peakNames, custom }: {
  point: { x: number; y: number };
  view: View;
  numPeaks: number;
  peakNames: string[];
  custom: string[];
}) {
  const { data: plot, isFetching } = useQuery({
    queryKey: ["map", "pixel", "plot", point.x, point.y, view],
    queryFn: () => getFittedSpectrumPlot({ x: point.x, y: point.y, num_peaks: numPeaks, mode: view }),
    placeholderData: keepPreviousData,
  });
  const figure = useMemo((): PlotlyJSON | undefined => plot && {
    ...plot,
    data: (plot.data as PixelTrace[]).map((trace) => {
      const { role, peak = 1 } = trace.meta ?? {};
      return role !== "peak" ? trace : {
        ...trace, name: peakName(peak - 1, peakNames), line: { ...trace.line, color: peakColor(peak - 1, custom) },
        showlegend: false, // the table below is their legend
      };
    }),
    layout: {
      ...plot.layout,
      title: undefined,
      margin: { l: 60, r: 10, t: 30, b: 45 },
      showlegend: true,
      legend: { orientation: "h", x: 0, y: 1, yanchor: "bottom", font: { size: 10 } },
      // The zoom stays from one view to the next, and after a refit.
      uirevision: "pixel",
    },
  }, [plot, peakNames, custom]);
  return <PlotlyChart figure={figure} height={300} loading={isFetching} />;
}
