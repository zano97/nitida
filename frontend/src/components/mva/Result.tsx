import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Loader2, Sheet } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Panel } from "@/components/ui/Panel";
import { toastExportError } from "@/components/charts/FigureExportButtons";
import { PlotlyChart, type PlotlyPointEvent } from "@/components/charts/PlotlyChart";
import { Notices } from "@/components/map/Notices";
import { pixelText } from "@/components/map/modelText";
import { exportResult, getFigure, getResult } from "@/api/mva";
import { TURN_AND_ZOOM } from "@/lib/plotlyExport";
import { saveBlob } from "@/lib/saveFile";
import { useAppStore } from "@/store/appStore";
import { ButtonChoice, Problem } from "./controls";
import { Correlations } from "./Correlations";
import { isOutdated } from "./methods";
import { PointInspector, usePositions } from "./PointInspector";
import type { RunKey } from "./state";
import { useResultPart } from "./useJob";

export const OUTDATED = "The features or the settings changed after this result. Run it again to use them.";

const VIEW_NAMES: Record<string, string> = {
  scores_scatter: "Scores 2D", scores_scatter_3d: "Scores 3D", spatial_score_map: "Score maps", scree: "Scree",
  loadings: "Loadings",
  abundance_map: "Abundance maps", abundances: "Abundances", endmembers: "Pure spectra",
  embedding: "Embedding 2D", embedding_3d: "Embedding 3D", spatial_embedding_map: "On the map",
  spatial_map: "Cluster map", source_scatter: "Scatter", centroid_spectra: "Cluster means", k_sweep: "Number of clusters",
  confusion_cv: "Confusion (cross-validation)", scores: "Scores", vip: "Importance",
  confusion_train: "Confusion (training)", rmsecv: "RMSECV", permutation: "Permutation test",
};

/** What a figure does not say by itself. */
const CAPTIONS: Record<string, string> = {
  confusion_cv: "How the model did with spectra that it had not seen.",
  confusion_train: "How the model did with the spectra that it learned from: this is no test.",
};

/** What a method found. While it runs again, and when that is stopped or fails, the result from before stays. */
export function Result({ name }: { name: RunKey }) {
  const run = useAppStore((s) => s.mva.runs[name]);
  const outdated = useAppStore((s) => isOutdated(s.mva, name));
  if (!run?.result) return null;
  const { id } = run.result;
  const notice = id !== run.id ? "This is the result of the run before." : outdated ? OUTDATED : undefined;
  return <ResultView id={id} name={name} notice={notice} />;
}

function ResultView({ id, name, notice }: { id: string; name: RunKey; notice?: string }) {
  const { data: result, error } = useResultPart(id, [], () => getResult(id));
  const [chosen, setChosen] = useState("");
  const [pixel, setPixel] = useState<number>();
  if (error) return <Problem error={error} />;
  if (!result) return null;
  const view = result.views.includes(chosen) ? chosen : result.views[0];
  return (
    <div className="space-y-3">
      <Panel title="Result" right={<SaveNumbers id={id} />} bodyClassName="space-y-3">
        <dl className="flex flex-wrap gap-x-6 gap-y-1 text-xs">
          {result.facts.map(({ label, value }) => (
            <div key={label}><dt className="inline text-muted-foreground">{label}: </dt><dd className="inline">{value}</dd></div>
          ))}
        </dl>
        <Notices lines={[...(notice ? [notice] : []), ...result.notes]} />
        {name === "correlation" ? <Correlations id={id} /> : (
          <>
            <ButtonChoice value={view} choices={result.views.map((v) => [v, VIEW_NAMES[v]])} onChange={setChosen} />
            <Figure key={view} id={id} view={view} onPixel={setPixel} />
          </>
        )}
      </Panel>
      {pixel !== undefined && <PointInspector result={id} pixel={pixel} onClose={() => setPixel(undefined)} />}
    </div>
  );
}

function SaveNumbers({ id }: { id: string }) {
  const { mutate, isPending } = useMutation({
    mutationFn: async () => {
      const { blob, filename } = await exportResult(id);
      return saveBlob(blob, filename);
    },
    onSuccess: (result) => {
      if (result === "saved") toast.success("Result saved (XLSX)");
    },
    onError: (e) => toastExportError("Export", e),
  });
  return (
    <Button size="sm" variant="outline" disabled={isPending} onClick={() => mutate()}
      title="Excel workbook: the numbers of the result, and how it was made">
      {isPending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sheet className="h-3.5 w-3.5" />} XLSX
    </Button>
  );
}

/** A click on a point or on a pixel gives its number. */
function Figure({ id, view, onPixel }: { id: string; view: string; onPixel: (pixel: number) => void }) {
  const { data: figure, error, isFetching } = useResultPart(id, ["figure", view], () => getFigure(id, view));
  const positions = usePositions();
  const [gap, setGap] = useState("");
  if (error) return <Problem error={error} />;

  // A marker has the number of its spectrum with it, a cell of a map only its place.
  const isMap = view.endsWith("_map");
  const hasNumbers = figure?.data.some((trace: any) => Array.isArray(trace.customdata?.[0]));
  const click = ({ x, y, customdata, traceName }: PlotlyPointEvent) => {
    if (Array.isArray(customdata)) onPixel(customdata[0]);
    else if (isMap && traceName && positions?.x && positions.y) {
      const pixel = positions.x.findIndex((at, i) => Math.abs(at - x) < 1e-6 && Math.abs(positions.y![i] - y) < 1e-6);
      if (pixel >= 0) onPixel(pixel);
      setGap(pixel >= 0 ? "" : `No spectrum was measured at ${pixelText(x, y)}.`);
    }
  };
  return (
    <>
      <PlotlyChart figure={figure} height={(figure?.layout.height as number) ?? 420} loading={isFetching} onPointClick={click} />
      {CAPTIONS[view] && <p className="text-xs text-muted-foreground">{CAPTIONS[view]}</p>}
      {!!figure?.layout.scene && <p className="text-xs text-muted-foreground">{TURN_AND_ZOOM}</p>}
      {(isMap || hasNumbers) && (
        <p className="text-xs text-muted-foreground">
          {gap || `Click a ${isMap ? "pixel" : "point"} to see its spectrum.`}
        </p>
      )}
    </>
  );
}
