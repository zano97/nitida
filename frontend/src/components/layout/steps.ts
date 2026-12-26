import { Activity, Crop, Grid3x3, Sigma, SlidersHorizontal, Upload, type LucideIcon } from "lucide-react";

import type { DataInfoResponse } from "@/types/api";

export interface Step {
  to: string;
  label: string;
  icon: LucideIcon;
  done: (info: DataInfoResponse) => boolean;
}

/** An analysis in its order. */
export const STEPS: Step[] = [
  { to: "/", label: "Data", icon: Upload, done: (info) => info.loaded },
  { to: "/background", label: "Background", icon: SlidersHorizontal, done: (info) => !!info.background_subtracted },
  { to: "/crop", label: "Crop", icon: Crop, done: (info) => !!info.has_crop },
  { to: "/fit", label: "Peak Fit", icon: Activity, done: (info) => !!info.has_fit },
  { to: "/map", label: "Map", icon: Grid3x3, done: (info) => !!info.has_map_results },
  { to: "/multivariate", label: "Multivariate", icon: Sigma, done: (info) => !!info.mva_results?.length },
];
/** The ones that follow each other. The multivariate analysis is one of its own, not what comes after a map. */
const PATH = STEPS.slice(0, -1);

export const isOnPage = ({ to }: { to: string }, pathname: string) =>
  to === "/" ? pathname === "/" : pathname.startsWith(to);

/** Why the loaded spectra cannot have this step, null when they can. */
export function whyNot({ to }: Step, info: DataInfoResponse | undefined): string | null {
  if (!info?.loaded) return null;
  const single = info.data_mode === "single";
  if (to === "/map" && info.data_mode !== "map") return single ? "One spectrum has no map" : "These spectra have no positions on a map";
  return to === "/multivariate" && single ? "One spectrum has nothing to be compared with" : null;
}

/**
 * The step to suggest, null when there is none. It follows the furthest step that is done,
 * not the first gap, and never leads back: someone who fits without a crop left it out on purpose.
 */
export function nextStep(info: DataInfoResponse | undefined, pathname: string): Step | null {
  if (!info?.loaded) return null;
  const next: Step | undefined = PATH[PATH.map((step) => step.done(info)).lastIndexOf(true) + 1];
  if (!next || STEPS.findIndex((step) => isOnPage(step, pathname)) >= STEPS.indexOf(next)) return null;
  return whyNot(next, info) ? null : next;
}
