import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";

import type { AnswerFigure as FigureOf } from "@/api/assistant";
import { getFitResults } from "@/api/fitting";
import { getFigure } from "@/api/mva";
import { getHeatmapPlot, getSpectrumPlot } from "@/api/visualization";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { EmptyState } from "@/components/common/EmptyState";
import { useFitFigure } from "@/components/fit/useFitFigure";
import { outliersOf, withTrace } from "@/components/map/ranges";
import { useMapResults } from "@/components/map/useMapResults";
import { Button } from "@/components/ui/button";
import { finalFitFigure, workingSpectrumFigure } from "@/lib/fitFigure";
import { useAppStore } from "@/store/appStore";
import type { PlotlyJSON } from "@/types/api";

interface ChartProps {
  figure: PlotlyJSON | null | undefined;
  height?: number;
  isError: boolean;
  refetch: () => unknown;
}

/** The text beside it says what it shows, and a title would lie under the buttons of the chart. */
function Chart({ figure, height = 380, isError, refetch }: ChartProps) {
  const untitled = useMemo(
    () => figure && { ...figure, layout: { ...figure.layout, title: undefined, margin: { ...(figure.layout.margin as object), t: 40 } } },
    [figure],
  );
  if (!figure && isError) {
    return (
      <EmptyState title="The figure cannot be drawn"
        action={<Button size="sm" variant="outline" onClick={() => void refetch()}>Try again</Button>} />
    );
  }
  return <PlotlyChart figure={untitled} loading height={height} />;
}

/** The figure of an answer. It is the one of its page, drawn from the analysis as it is now. */
export function AnswerFigure({ figure }: { figure: FigureOf }) {
  switch (figure.kind) {
    case "fit": return <Fit />;
    case "spectrum": return <Spectrum />;
    case "map": return <Heatmap parameter={figure.parameter} label={figure.label} hideNoise={figure.hide_noise} />;
    case "groups": return <Groups model={figure.model} view={figure.view} />;
  }
}

function Fit() {
  const { data: fit } = useQuery({ queryKey: ["fitting", "results"], queryFn: getFitResults });
  const { figure, isError, refetch } = useFitFigure(fit, true);
  return <Chart figure={useMemo(() => figure && finalFitFigure(figure), [figure])} isError={isError} refetch={refetch} />;
}

function Spectrum() {
  const { data, isError, refetch } = useQuery({
    queryKey: ["viz", "spectrum-plot", "fit-preview"],
    queryFn: () => getSpectrumPlot({ show_processed: true }),
  });
  return <Chart figure={useMemo(() => data && workingSpectrumFigure(data), [data])} isError={isError} refetch={refetch} />;
}

/** A few values far from all the others would take up its colours: they get the first or the last one. */
function Heatmap({ parameter, label, hideNoise }: { parameter: string; label: string; hideNoise: boolean }) {
  const { version } = useMapResults();
  const colorscale = useAppStore((s) => s.heatmapColorscale);
  const request = { parameter, hide_noise: hideNoise, colorscale, colorbar_label: label, show_values: false };
  const { data, isError, refetch } = useQuery({
    queryKey: ["viz", "heatmap-plot", request, version],
    queryFn: () => getHeatmapPlot(request),
  });
  const outliers = useMemo(() => outliersOf(data), [data]);
  const figure = useMemo(() => {
    const [zmin, zmax] = outliers?.others ?? [];
    return data && (outliers ? withTrace(data, { zmin, zmax }) : data);
  }, [data, outliers]);
  return (
    <div>
      <Chart figure={figure} isError={isError} refetch={refetch} />
      {outliers && (
        <p className="mt-1 text-xs text-muted-foreground">
          {outliers.count === 1 ? "One value is" : `${outliers.count} values are`} far from all the others and not counted in the colours.
        </p>
      )}
    </div>
  );
}

function Groups({ model, view }: { model: string; view: string }) {
  const { data, isError, refetch } = useQuery({ queryKey: ["mva", "answer", model, view], queryFn: () => getFigure(model, view) });
  // Several maps, one below the other, say how high they are.
  return <Chart figure={data} height={data?.layout.height as number | undefined} isError={isError} refetch={refetch} />;
}
