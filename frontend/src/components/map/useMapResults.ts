import { useEffect, useMemo } from "react";
import { useQuery, type QueryClient } from "@tanstack/react-query";
import { useShallow } from "zustand/react/shallow";

import { getDataInfo } from "@/api/data";
import { getMapResults } from "@/api/map";
import { availableParameter, quantityOf } from "@/components/map/parameterNames";
import { mapPeakNames, type FitModelState } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import type { MapResultsResponse } from "@/types/api";

/** The peak table of the Fit page and the options that go with it. */
export function useFitModel(): FitModelState {
  return useAppStore(
    useShallow(({ peaks, fitMethod, peakShape, useRigidConstraints, maxShift }) => ({
      peaks, fitMethod, peakShape, useRigidConstraints, maxShift,
    })),
  );
}

const NONE: Record<string, string> = {};

/** The map on screen, and what its peaks are called. */
export function useMapResults() {
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  const exists = !!info?.has_map_results;
  const { data, isLoading } = useQuery({
    queryKey: ["map", "results"],
    queryFn: getMapResults,
    enabled: exists,
    retry: false,
  });
  // The server says whether there is a map: the cache may still have one that is gone.
  const results = exists ? data : undefined;
  const peaks = useAppStore((s) => s.peaks);
  const peakNames = useMemo(
    () => (results?.info ? mapPeakNames(results.info, peaks) : []),
    [results, peaks],
  );
  return {
    results,
    isLoading,
    run: results?.info,
    peakNames,
    parameters: results?.available_parameters ?? [],
    /** What each of them is called in a formula. */
    formulaNames: results?.formula_names ?? [],
    /** The parameters the user made: name → formula. */
    ownFormulas: results?.own_formulas ?? NONE,
    /** Pixels the user refitted by hand. */
    refitted: results?.refitted_pixels ?? 0,
    /** The background, the crop or the cosmic ray removal changed after the map was made. */
    stale: results?.stale ?? false,
    /** Goes up with every change of the map: part of the key of everything drawn from it. */
    version: results?.map_results_version ?? 0,
  };
}

/**
 * The parameter to show, and how to choose another: the chosen quantity, whatever it is called in this map
 * (the peak may have another number now); without it the parameter of that name, or the first of the map.
 * One that stands for another quantity than before (that peak is gone, another formula) is chosen again: the
 * ranges and names typed for the old one are put away then, since heights of one peak would colour the
 * positions of another. `onChange`: what was typed in the view itself goes too.
 */
export function useShownParameter(onChange?: () => void): [string | null, (parameter: string) => void] {
  const { parameters, formulaNames, run, ownFormulas } = useMapResults();
  const { mapParameter: chosen, mapQuantity } = useAppStore(useShallow(({ mapParameter, mapQuantity }) => ({ mapParameter, mapQuantity })));
  const written = Object.fromEntries(parameters.map((name, i) => [name, formulaNames[i]]));
  const quantity = (name: string) => quantityOf(name, run?.peak_ids ?? [], ownFormulas, written);
  const parameter = parameters.find((name) => quantity(name) === mapQuantity) ?? availableParameter(chosen, parameters);
  const choose = (next: string) => {
    useAppStore.getState().setMapParameter(next, quantity(next));
    if (quantity(next) !== mapQuantity) onChange?.();
  };
  const replaced = parameter !== null && (parameter !== chosen || quantity(parameter) !== mapQuantity);
  useEffect(() => {
    if (replaced) choose(parameter);
  });
  return [parameter, choose];
}

/** Pixels or parameters of the map changed: get everything made from it again. `removed` is a parameter it no longer has. */
export async function refreshMap(qc: QueryClient, version: number | undefined, removed?: string): Promise<void> {
  // The figures are keyed on the version, so with the new one they are asked for right now, and not of what is gone.
  if (version !== undefined) {
    qc.setQueryData<MapResultsResponse>(["map", "results"], (old) => {
      const stays = (_: string, i: number) => old!.available_parameters[i] !== removed;
      return old && {
        ...old, map_results_version: version,
        available_parameters: old.available_parameters.filter(stays), formula_names: old.formula_names?.filter(stays),
      };
    });
  }
  qc.removeQueries({ queryKey: ["viz", "heatmap-plot"] });
  qc.removeQueries({ queryKey: ["viz", "surface-plot"] });
  await Promise.all([
    // The job is not a result: asking for it again would only make its progress flicker.
    qc.invalidateQueries({ queryKey: ["map"], predicate: (query) => query.queryKey[1] !== "job" }),
    // Tells the Multivariate page that the values it was using have changed.
    qc.invalidateQueries({ queryKey: ["data", "info"] }),
  ]);
}
