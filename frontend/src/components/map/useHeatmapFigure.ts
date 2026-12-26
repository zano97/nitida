import { useMemo } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";

import { getHeatmapPlot } from "@/api/visualization";
import { figureLabel } from "@/components/map/parameterNames";
import { completeRange, outliersOf, valueSpan, withTrace } from "@/components/map/ranges";
import { useMapResults, useShownParameter } from "@/components/map/useMapResults";
import { useAppStore } from "@/store/appStore";
import type { HeatmapPlotRequest } from "@/types/api";

/**
 * The heatmap for the options set in the 2D Heatmap tab. The Export tab asks for the same
 * one, so what it saves is what the heatmap tab shows, straight from the query cache.
 */
export function useHeatmapFigure() {
  const { peakNames, version } = useMapResults();
  const [parameter, chooseParameter] = useShownParameter();
  const colorscale = useAppStore((s) => s.heatmapColorscale);
  const labels = useAppStore((s) => s.heatmapLabels);
  const fonts = useAppStore((s) => s.heatmapFonts);
  const interpolation = useAppStore((s) => s.heatmapInterpolation);
  const min = useAppStore((s) => s.heatmapMin);
  const max = useAppStore((s) => s.heatmapMax);
  const showValues = useAppStore((s) => s.heatmapShowValues);
  const freeZoom = useAppStore((s) => s.heatmapFreeZoom);
  const hideNoise = useAppStore((s) => s.hideNoise);

  const name = parameter ? figureLabel(parameter, peakNames) : undefined;
  const request: HeatmapPlotRequest | null = parameter ? {
    parameter,
    hide_noise: hideNoise,
    colorscale,
    interpolation,
    title: labels.title,
    x_label: labels.xLabel,
    y_label: labels.yLabel,
    colorbar_label: labels.colorbarLabel || name,
    fonts,
    show_values: showValues,
    free_zoom: freeZoom,
  } : null;
  const { data: plot, isFetching, isPlaceholderData } = useQuery({
    // The version changes with every refit and custom parameter: always a fresh figure.
    queryKey: ["viz", "heatmap-plot", request, version],
    queryFn: () => getHeatmapPlot(request!),
    enabled: !!request,
    placeholderData: keepPreviousData,
  });

  const automatic = useMemo(() => valueSpan(plot), [plot]);
  const outliers = useMemo(() => outliersOf(plot), [plot]);
  const figure = useMemo(() => {
    const range = completeRange([min, max], automatic);
    return plot && {
      ...withTrace(plot, {
        // A click on a cell carries this name, a click beside the map does not.
        name: "map",
        ...(range ? { zmin: range[0], zmax: range[1] } : {}),
        ...(showValues ? {} : { hoverinfo: "none" }),
      }),
      // The pixels are where they were: a refit, other colours or another parameter keep the zoom.
      layout: { ...plot.layout, uirevision: "map" },
    };
  }, [plot, automatic, min, max, showValues]);

  return {
    figure,
    /** Smallest and largest value on the map: the colour range when none is typed. */
    automatic,
    outliers,
    isFetching,
    /** `figure` is still the one of the options before: the new one is on its way. */
    isStale: isPlaceholderData,
    parameter,
    chooseParameter,
  };
}
