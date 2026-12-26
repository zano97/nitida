import type { MvaFeatures } from "@/api/mva";

/* What the store keeps of the Multivariate page: the choices of the user, and which results they led to. */

export type FeatureMode = "full_spectra" | "bands" | "peak_params";
export type BandMode = "uniform" | "custom" | "keypoints";
export type Aggregator = "mean" | "median" | "sum" | "integral" | "max";
export type RowNorm = "none" | "total_area" | "max" | "vector" | "snv" | "msc";
export type Scaling = "none" | "autoscale" | "pareto";

export type Decomposition = "pca" | "nmf" | "vca" | "mcr" | "umap" | "tsne";
export type ClusterAlgorithm = "kmeans" | "gmm" | "agglomerative" | "hdbscan" | "spectral";
export type Classifier = "plsda" | "svm" | "random_forest" | "logistic_regression" | "knn" | "gradient_boosting";

/** What clusters and correlations are made of: the features, or the result of a method. */
export type Source = "features" | Decomposition;
/** What has a result of its own: every method of the Components tab, and the other tabs. */
export type RunKey = Decomposition | "clustering" | "correlation" | "supervised";

/** Parameters of the map, and formulas of them. */
export interface Quantities {
  selected: string[];
  derived: { name: string; expression: string }[];
}

export type OptionValue = number | string | null;

/** Spectra by their numbers. `made_by`: the parameter of the map whose values, from one limit to below the
 *  next, gave them. */
export interface SpectraClass {
  name: string;
  row_ids: number[];
  made_by?: { parameter: string; from?: number; below?: number };
}

/** A job, with the choices that it was started with. */
interface Run {
  id: string;
  made_with: string;
}

/** The last job of a method, and in `result` the last one that got to its end: a result has the number of
 *  its job. `failed`: this one ended without a result. */
type LastRun = Run & { result?: Run; failed?: boolean };

export interface MvaSlice {
  /** `mva_version` of the data that the results belong to. Null when they come from the disk: the server
   *  has not said yet which of them there are. */
  data_version: number | null;
  /** The methods whose results are gone: told until one is run again. */
  lost: RunKey[];
  activeTab: "unsupervised" | "clustering" | "correlation" | "supervised";
  feature: {
    mode: FeatureMode;
    bands: {
      submode: BandMode;
      aggregator: Aggregator;
      /** Without a start or a stop: from the first to the last point of the spectra. */
      uniform: { start: number | null; stop: number | null; size: number | null };
      custom: { min: number; max: number; name?: string }[];
      keypoints: { shift: number; tolerance: number }[];
    };
    peak_params: Quantities;
    /** The features that the server has now, with the choices they were built with. */
    built: null | (MvaFeatures & { made_with: string });
  };
  preprocessing: { row_norm: RowNorm; scaling: Scaling };
  /** What the user changed of the options in `methods.ts`. */
  options: Record<string, Record<string, OptionValue>>;
  unsupervised: { method: Decomposition };
  clustering: { source: Source; algorithm: ClusterAlgorithm; sweep: boolean };
  correlation: { source: Source; targets: Quantities };
  supervised: { method: Classifier; classes: SpectraClass[]; permutation: boolean };
  runs: Partial<Record<RunKey, LastRun>>;
}

export const INITIAL_MVA: MvaSlice = {
  data_version: null,
  lost: [],
  activeTab: "unsupervised",
  feature: {
    mode: "full_spectra",
    bands: {
      submode: "uniform",
      aggregator: "mean",
      uniform: { start: null, stop: null, size: 10 },
      custom: [],
      keypoints: [],
    },
    peak_params: { selected: [], derived: [] },
    built: null,
  },
  preprocessing: { row_norm: "none", scaling: "autoscale" },
  options: {},
  unsupervised: { method: "pca" },
  clustering: { source: "features", algorithm: "kmeans", sweep: false },
  correlation: { source: "features", targets: { selected: [], derived: [] } },
  supervised: { method: "plsda", classes: [], permutation: false },
  runs: {},
};

/** What is left when these are the results that the server has. */
export function onlyResults(mva: MvaSlice, known: string[]): MvaSlice {
  const runs: MvaSlice["runs"] = {};
  const lost = new Set(mva.lost);
  for (const key of Object.keys(mva.runs) as RunKey[]) {
    const run = mva.runs[key]!;
    const { result } = run;
    if (known.includes(run.id)) runs[key] = run;
    else if (result && known.includes(result.id)) runs[key] = { ...result, result };
    else if (result || !run.failed) lost.add(key);
  }
  // While a result of the same features is there, the data under them have not changed.
  const { built } = mva.feature;
  const valid = built && Object.values(runs).some((run) => run.made_with.startsWith(built.made_with));
  return { ...mva, lost: [...lost], feature: { ...mva.feature, built: valid ? built : null }, runs };
}
