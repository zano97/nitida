import { useEffect, useRef, useState } from "react";
import axios from "axios";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Activity } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { PageHead } from "@/components/ui/PageHead";
import { EmptyState } from "@/components/common/EmptyState";
import { PresetsPanel } from "@/components/common/PresetsPanel";
import { FitButton } from "@/components/fit/FitButton";
import { FitChart, type FitView } from "@/components/fit/FitChart";
import { FitResults } from "@/components/fit/FitResults";
import { ModelPanel } from "@/components/fit/ModelPanel";
import { PeakTable } from "@/components/fit/PeakTable";
import { pixelText, spectrumText } from "@/components/map/modelText";
import { getDataInfo } from "@/api/data";
import { detectPeaks, getFitResults, runFit } from "@/api/fitting";
import { getSystemStatus } from "@/api/system";
import { buildPeakModel, differsFromFit, enabledPeaks, fittedRange, makePeak, type PeakRow } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import { rememberLastUsed } from "@/store/presetStore";

/** The peaks of the spectrum on screen, with the options of the peak table. */
async function findPeaks(): Promise<PeakRow[]> {
  const s = useAppStore.getState();
  const { peaks } = await detectPeaks({
    prominence: s.peakSensitivity, width: s.minPeakWidth, num_peaks: s.detectCount, peak_shape: s.peakShape,
  });
  if (!peaks.length) throw new Error("No peak found. Lower the smallest peak in the auto-detect options, or add the peaks by hand.");
  return peaks.map(({ position, width }) => makePeak({ position, width }));
}

/** The API client shows its own errors; the ones thrown here are for the user too. */
const showOwnError = (e: Error) => {
  if (!axios.isAxiosError(e)) toast.error(e.message, { id: "fit-error" });
};

export function FitPage() {
  const qc = useQueryClient();
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  const { data: status } = useQuery({ queryKey: ["system", "status"], queryFn: getSystemStatus });
  const { data: fit, isFetching } = useQuery({
    queryKey: ["fitting", "results"], queryFn: getFitResults, enabled: !!info?.loaded,
  });
  const lmfitAvailable = status?.lmfit_available ?? true;
  const fitMethod = useAppStore((s) => s.fitMethod);
  const cropRange = useAppStore((s) => s.cropRange);
  const changed = useAppStore((s) => !!fit && differsFromFit(buildPeakModel(s), fit.spec));
  const { setPeaks, undoPeaks, setLastFit, setFitMethod } = useAppStore.getState();

  // The page opens on the fit, or on the start of the next one if something changed after it.
  const openedOn = useRef<FitView | null>(null);
  // While it is asked for again, the old answer does not know of that change yet.
  if (fit !== undefined && !isFetching && !openedOn.current) {
    openedOn.current = !fit || changed || fit.stale ? "spectrum" : "fit";
  }
  const [chosenView, setView] = useState<FitView | null>(null);
  const view = chosenView ?? openedOn.current ?? "spectrum";
  const [adding, setAdding] = useState(false);
  const [activePeak, setActivePeak] = useState<string | null>(null);
  // Another spectrum was chosen, or a preset prepares it in another way: that one is on screen then.
  const stale = !!fit?.stale;
  const chosenSample = info?.sample_coords?.join();
  useEffect(() => {
    if (stale && openedOn.current) setView("spectrum");
  }, [stale, chosenSample]);

  useEffect(() => {
    if (!lmfitAvailable && fitMethod === "lmfit") setFitMethod("curve_fit");
  }, [lmfitAvailable, fitMethod, setFitMethod]);

  // What auto-detect put in the table. As long as nobody touched it, moving the
  // sensitivity detects again; peaks set by hand are only replaced by the button.
  const detected = useRef<PeakRow[] | null>(null);
  // The table that they took the place of, also when they were found again with other options.
  const replaced = useRef<PeakRow[] | null>(null);
  const fillTable = (rows: PeakRow[]) => {
    const { peaks } = useAppStore.getState();
    if (peaks !== detected.current) replaced.current = peaks.length ? peaks : null;
    setPeaks(rows);
    detected.current = useAppStore.getState().peaks;
  };
  const asked = useRef(0);
  const detectMut = useMutation({
    mutationFn: async () => {
      const number = ++asked.current;
      return { number, rows: await findPeaks() };
    },
    onSuccess: ({ number, rows }) => {
      if (number !== asked.current) return;       // asked again meanwhile, with other options
      setView("spectrum");
      fillTable(rows);
      const before = replaced.current;
      if (!before) {
        toast.dismiss("peaks-detected");        // it would tell of other peaks
        return;
      }
      toast.success(rows.length === 1 ? "1 peak found" : `${rows.length} peaks found`, {
        id: "peaks-detected",
        description: "They took the place of the ones in the table.",
        duration: 10_000,
        // Not the last step: the table may have changed since, or be there again already.
        action: { label: "Undo", onClick: () => { if (useAppStore.getState().peaks !== before) setPeaks(before); } },
      });
    },
    onError: showOwnError,
  });
  const redetect = useRef<number>();
  const onDetectionChange = () => {
    window.clearTimeout(redetect.current);
    redetect.current = window.setTimeout(() => {
      const { peaks } = useAppStore.getState();
      if (peaks.length && peaks === detected.current) detectMut.mutate();
    }, 250);
  };
  useEffect(() => () => window.clearTimeout(redetect.current), []);

  const fitMut = useMutation({
    mutationFn: async () => {
      if (!useAppStore.getState().peaks.length) fillTable(await findPeaks());
      const state = useAppStore.getState();
      return { ids: enabledPeaks(state.peaks).map((row) => row.id), result: await runFit(buildPeakModel(state)) };
    },
    onSuccess: ({ ids, result }) => {
      setLastFit({ ids, fittedAt: result.fit_context.fitted_at ?? null });
      qc.setQueryData(["fitting", "results"], result);
      qc.invalidateQueries({ queryKey: ["viz", "fit-plot"] });
      qc.invalidateQueries({ queryKey: ["data", "info"] });
      setAdding(false);
      setView("fit");
      toast.dismiss("loaded");          // "Repeat it" would now replace this fit's settings
      rememberLastUsed().catch(() => undefined);
    },
    onError: showOwnError,
  });

  const range = fittedRange(info?.shift_range, cropRange);
  const fitButton = <FitButton busy={fitMut.isPending} guide={!fit} range={range} onFit={() => fitMut.mutate()} />;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // Not one that has closed a window, like the chart in full screen.
      if (e.key === "Escape" && !e.defaultPrevented) setAdding(false);
      const typing = (e.target as Element | null)?.closest?.("input, textarea");
      if (!typing && (e.metaKey || e.ctrlKey) && !e.shiftKey && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undoPeaks();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [undoPeaks]);

  if (!info?.loaded) {
    return (
      <EmptyState
        icon={Activity}
        title="Load a dataset first"
        description="Peak fitting needs a spectrum. Your peak table and presets are kept for when it is there."
        action={<Button asChild variant="outline"><Link to="/">Go to the Data page</Link></Button>}
      />
    );
  }

  const isMap = (info.data_mode ?? "map") === "map";
  // A fit stays that of the spectrum it was made on.
  const place = view === "fit" && fit ? fit.fit_context.sample_coords : info.sample_coords;
  const sample = !place || info.data_mode === "single" ? undefined
    : isMap ? pixelText(...place) : spectrumText(place[0], info.spectrum_names);

  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Step 04 · Deconvolution"
        title="Peak fitting"
        desc={isMap ? "Set the peaks, fit them on this spectrum, then use the same table for the whole map."
          : info.data_mode === "single" ? "Set the peaks and fit them."
          : "Set the peaks and fit them. Pick another spectrum in the sidebar: the table stays."}
      />
      <div className="grid items-start gap-5 min-[1180px]:grid-cols-[minmax(380px,430px)_minmax(0,1fr)]">
        <div className="space-y-5">
          <PeakTable
            shiftRange={range}
            forMap={isMap}
            detecting={detectMut.isPending}
            adding={adding}
            onAddingChange={(on) => { setAdding(on); if (on) setView("spectrum"); }}
            onDetect={() => detectMut.mutate()}
            onDetectionChange={onDetectionChange}
            onActivePeak={setActivePeak}
          />
          <ModelPanel lmfitAvailable={lmfitAvailable} forMap={isMap} />
          <PresetsPanel />
        </div>
        <div className="min-w-0 space-y-5 max-[1179px]:order-first">
          <FitChart fit={fit} view={view} adding={adding} activePeak={activePeak} range={range} sample={sample} action={fitButton}
            onViewChange={(next) => { setView(next); if (next === "fit") setAdding(false); }} />
          {fit && <FitResults fit={fit} changed={changed} action={fitButton} />}
        </div>
      </div>
    </div>
  );
}
