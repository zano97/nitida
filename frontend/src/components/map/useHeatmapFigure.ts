import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";

import { useAppStore } from "@/store/appStore";
import { getMapResults } from "@/api/map";
import { getHeatmapPlot } from "@/api/visualization";
import type { HeatmapPlotRequest } from "@/types/api";

/**
 * The heatmap figure for the options currently set in the 2D Heatmap tab.
 *
 * Shared by HeatmapPanel (display) and MapExportPanel (PNG / SVG / HTML export):
 * both build the SAME query key and request from the store, so the Export tab
 * gets the exact figure JSON the heatmap tab shows — straight from the
 * react-query cache — instead of a hard-coded "Viridis / no interpolation"
 * rebuild that never matched the screen.
 *
 * `fallbackParameter` is used only while no heatmap parameter has been picked
 * yet (e.g. the app reopened directly on the Export tab).
 */
export function useHeatmapFigure(fallbackParameter?: string) {
  const selected = useAppStore((s) => s.heatmapParameter);
  const colorscale = useAppStore((s) => s.heatmapColorscale);
  const labels = useAppStore((s) => s.heatmapLabels);
  const fonts = useAppStore((s) => s.heatmapFonts);
  const interpolation = useAppStore((s) => s.heatmapInterpolation);
  const min = useAppStore((s) => s.heatmapMin);
  const max = useAppStore((s) => s.heatmapMax);
  const showGrid = useAppStore((s) => s.heatmapShowGrid);
  const showValues = useAppStore((s) => s.heatmapShowValues);
  const highRes = useAppStore((s) => s.heatmapHighRes);
  const freeZoom = useAppStore((s) => s.heatmapFreeZoom);

  const parameter = selected || fallbackParameter || null;

  // Track the map-pivot version — bumps on every refit / custom parameter /
  // revert. Keying the plot query on it guarantees a fresh fetch after any
  // mutation, even if plain invalidation happens to be a no-op.
  const { data: mapResults } = useQuery({
    queryKey: ["map", "results"],
    queryFn: getMapResults,
  });
  const mapVersion = mapResults?.map_results_version ?? 0;

  const request = useMemo<HeatmapPlotRequest | null>(
    () =>
      parameter
        ? {
            parameter,
            colorscale,
            min_val: min ?? undefined,
            max_val: max ?? undefined,
            interpolation,
            title: labels.title,
            x_label: labels.xLabel,
            y_label: labels.yLabel,
            colorbar_label: labels.colorbarLabel,
            fonts,
            show_grid: showGrid,
            show_values: showValues,
            high_res: highRes,
            free_zoom: freeZoom,
          }
        : null,
    [parameter, colorscale, min, max, interpolation, labels, fonts, showGrid, showValues, highRes, freeZoom],
  );

  const { data: figure, isFetching, isPlaceholderData } = useQuery({
    queryKey: [
      "viz",
      "heatmap-plot",
      parameter,
      colorscale,
      min,
      max,
      labels,
      fonts,
      interpolation,
      showGrid,
      showValues,
      highRes,
      freeZoom,
      mapVersion,
    ],
    queryFn: () => getHeatmapPlot(request!),
    enabled: !!request,
    placeholderData: (prev) => prev,
  });

  return {
    figure,
    isFetching,
    /** true while `figure` is still the PREVIOUS options' figure (new one loading) */
    isStale: isPlaceholderData,
    request,
    parameter,
    mapVersion,
  };
}
