import { useMemo } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";

import { getFitPlot } from "@/api/visualization";
import { styledFitFigure } from "@/lib/fitFigure";
import { fitPeakNames } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import type { FitResultResponse } from "@/types/api";

/** The figure of the last fit with the names, the colours and the sizes the user gave. */
export function useFitFigure(fit: FitResultResponse | null | undefined, residuals: boolean) {
  const state = useAppStore();
  const { peaks, peakColors, publicationLabels: labels } = state;
  const { data: raw, isError, refetch } = useQuery({
    queryKey: ["viz", "fit-plot", residuals, labels],
    queryFn: () => getFitPlot({
      show_residuals: residuals, title: labels.title, x_label: labels.xLabel, y_label: labels.yLabel,
    }),
    enabled: !!fit,
    placeholderData: keepPreviousData,
  });
  const names = fit ? fitPeakNames(fit, state.lastFit, peaks) : [];
  const namesKey = JSON.stringify(names);
  const figure = useMemo(
    () => raw && styledFitFigure(raw, {
      fonts: state.publicationFonts,
      colors: state.publicationColors,
      legends: state.publicationLegends,
      peakNames: JSON.parse(namesKey),
      peakColors,
      fillOpacity: state.peakFillOpacity,
    }),
    [raw, namesKey, peakColors, state.publicationFonts, state.publicationColors,
      state.publicationLegends, state.peakFillOpacity],
  );
  return { raw, names, figure, isError, refetch };
}
