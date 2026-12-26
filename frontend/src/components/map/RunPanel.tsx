import { useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2, Pencil, Play, X } from "lucide-react";

import { Fold } from "@/components/common/Fold";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Panel } from "@/components/ui/Panel";
import { Progress } from "@/components/ui/progress";
import { OutsidePeaks } from "@/components/fit/OutsidePeaks";
import { ENGINE_NAMES, limitsText, pixelCount, plain, SHAPE_NAMES } from "@/components/map/modelText";
import { Notices } from "@/components/map/Notices";
import { useFitModel, useMapResults } from "@/components/map/useMapResults";
import { getFitResults } from "@/api/fitting";
import { cancelMapAnalysis, startMapAnalysis } from "@/api/map";
import { useMapJob } from "@/hooks/useMapJob";
import { buildPeakModel, differsFromFit, enabledPeaks, fittedRange, invalidLimits, peaksOutside } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import { rememberLastUsed } from "@/store/presetStore";
import type { DataInfoResponse, MapStatusResponse } from "@/types/api";

/** What the next map will use, the button that starts it, and its progress. */
export function RunPanel({ info }: { info: DataInfoResponse }) {
  const qc = useQueryClient();
  const { job, running, progress } = useMapJob();
  const { run, refitted, stale } = useMapResults();
  const { data: fit, isPending: fitUnknown } = useQuery({ queryKey: ["fitting", "results"], queryFn: getFitResults });
  const [useNeighbours, setUseNeighbours] = useState(true);

  const table = useFitModel();
  const model = buildPeakModel(table);
  const hasTable = model.num_peaks > 0;
  const wrongLimits = table.useRigidConstraints && enabledPeaks(table.peaks).some((p) => invalidLimits(p).length > 0);
  const range = fittedRange(info.shift_range, useAppStore((s) => s.cropRange));
  const outside = !!range && peaksOutside(table, range).length > 0;
  // Without peaks in the table the server repeats the last fit of the Fit page.
  const next = hasTable ? model : fit?.spec;
  const peaks = hasTable
    ? (model.peaks ?? []).map((p) => ({ position: p.position, name: p.assignment }))
    : (fit?.peaks ?? []).map((p, i) => ({
        position: fit?.spec.peaks[i]?.position ?? p.position, name: fit?.spec.labels[i],
      }));

  const count = next?.num_peaks === 1 ? "1 peak" : `${next?.num_peaks} peaks`;

  const start = useMutation({
    mutationFn: () => startMapAnalysis({
      ...(hasTable ? { ...model, rows: enabledPeaks(table.peaks).map((row) => row.id) } : {}), use_reference_point: useNeighbours,
    }),
    onSuccess: async ({ job_id }) => {
      // An empty table must not take the place of the settings of the last fit.
      if (hasTable) rememberLastUsed().catch(() => undefined);
      // A status asked for before the start would put the previous job back.
      await qc.cancelQueries({ queryKey: ["map", "job"] });
      qc.setQueryData<MapStatusResponse>(["map", "job"], { job_id, status: "running", progress: 0, message: null });
    },
    // Refused because a map started from another window is running: follow that one.
    onError: () => qc.invalidateQueries({ queryKey: ["map", "job"] }),
  });

  const otherPeaks = !!run && !!next?.peaks?.length && differsFromFit(next, run.spec);
  const notices = [
    job?.status === "error" && `The last run failed. ${job.message ?? ""}`,
    job?.status === "cancelled" && run && "The last run was cancelled.",
    // Why the map on screen is not the one that a run would give now, in one line.
    otherPeaks && stale ? "The map below was made with other peaks or options, and with another background, crop or cosmic ray removal. Run it again to use those of now."
      : otherPeaks ? "The map below was made with other peaks or options. Run it again to use the ones above."
      : stale ? "The background, the crop or the cosmic ray removal changed after the map below. Run it again to use them."
      : run && (job?.status === "error" || job?.status === "cancelled") && "The map below is the one from before.",
    wrongLimits && "Some limits have a minimum above the maximum. Correct them on the Fit page first.",
    !hasTable && next && "There are no peaks to fit in the peak table: the map repeats the last fit of the Fit page.",
    hasTable && fit && differsFromFit(model, fit.spec) &&
      "The peak table changed after the last fit. Fit one spectrum on the Fit page to check it first.",
    refitted > 0 && `Running again also replaces what you refitted by hand (${pixelCount(refitted)}).`,
  ].filter((line): line is string => !!line);

  return (
    <Panel
      title="Fit the whole map"
      right={
        <Button asChild size="sm" variant="outline">
          <Link to="/fit"><Pencil className="h-3.5 w-3.5" /> Edit peaks and limits</Link>
        </Button>
      }
      bodyClassName="space-y-4"
    >
      {next ? (
        // Once there is a map, it is what one looks at.
        <Fold open={!run} title={`${count}, ${SHAPE_NAMES[next.peak_shape]}, ${limitsText(next)}`}>
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-sm">
            <Fact name={count}>
              {peaks.map((p) => plain(p.position) + (p.name ? ` (${p.name})` : "")).join(", ")} cm⁻¹
            </Fact>
            <Fact name="Peak shape">{SHAPE_NAMES[next.peak_shape]}</Fact>
            <Fact name="Engine">{ENGINE_NAMES[next.method]}</Fact>
            <Fact name="Limits">{limitsText(next)}</Fact>
            <Fact name="Background">{info.background_subtracted ? "subtracted, as on the Background page" : "not subtracted"}</Fact>
            <Fact name="Crop">{info.has_crop ? "applied, as on the Crop page" : "none, the whole spectrum is used"}</Fact>
          </dl>
          <label className="flex cursor-pointer items-center gap-2 text-sm">
            <Checkbox checked={useNeighbours} onCheckedChange={(v) => setUseNeighbours(v === true)} disabled={running} />
            Use the solutions of neighbouring pixels (recommended)
          </label>
        </Fold>
      ) : !fitUnknown && (
        <p className="text-sm">
          There are no peaks to fit yet.{" "}
          <Link to="/fit" className="font-medium underline underline-offset-4">Set them on the Fit page</Link>
          {" "}and try them on one spectrum, then come back here.
        </p>
      )}

      {running ? (
        <JobProgress progress={progress} message={job?.message} hasMap={!!run} />
      ) : (
        <>
          <OutsidePeaks range={range} />
          <Notices lines={notices} />
          <Button variant="accent" className={"w-full" + (run ? "" : " guide-glow")}
            onClick={() => start.mutate()} disabled={!next || wrongLimits || outside || start.isPending}>
            {start.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {info.num_spectra ? `Fit all ${pixelCount(info.num_spectra)}` : "Fit the whole map"}
          </Button>
        </>
      )}
    </Panel>
  );
}

function Fact({ name, children }: { name: string; children: ReactNode }) {
  return (
    <>
      <dt className="text-muted-foreground">{name}</dt>
      <dd>{children}</dd>
    </>
  );
}

/** Mounted while a map runs. */
function JobProgress({ progress, message, hasMap }: { progress: number; message?: string | null; hasMap: boolean }) {
  const cancel = useMutation({ mutationFn: cancelMapAnalysis });
  const stopping = cancel.isPending || !!cancel.data?.cancelled;
  return (
    <div className="space-y-2">
      <div className="flex items-center gap-3 text-sm">
        <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
        <span className="flex-1">{stopping ? "Stopping…" : (message ?? "Fitting the spectra of the map…")}</span>
        <span className="num">{Math.round(progress * 100)}%</span>
        <Button size="sm" variant="outline" onClick={() => cancel.mutate()} disabled={stopping}>
          <X className="h-3.5 w-3.5" /> Cancel
        </Button>
      </div>
      <Progress value={progress * 100} />
      {hasMap && (
        <p className="text-xs text-muted-foreground">The map below is the one from before. It stays until this run ends.</p>
      )}
    </div>
  );
}
