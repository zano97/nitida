/* The methods of the page: what they are called, what can be chosen for them, and what the server is
 * asked for. The panels show these options and the requests carry them, so the two always agree. */
import type { MvaCapabilities, MvaFeatures } from "@/api/mva";
import { parameterLabel } from "@/components/map/parameterNames";
import { digest } from "@/utils/digest";
import type {
  Classifier, ClusterAlgorithm, Decomposition, MvaSlice, OptionValue, RowNorm, RunKey, Scaling, Source,
} from "./state";

/** Something to choose, with what it does. */
export interface Method {
  label: string;
  note: string;
}

// ---------------------------------------------------------------- options

type Limit = number | ((mva: MvaSlice) => number);
interface NumberOption {
  label: string;
  initial: number | null;
  min: Limit;
  max: Limit;
  whole: boolean;
  step?: number;
  /** The field may be empty: what applies then. */
  empty?: string;
}
interface ChoiceOption {
  label: string;
  initial: string;
  choices: Record<string, string>;
}
type Option = NumberOption | ChoiceOption;

const whole = (label: string, initial: number | null, min: Limit, max: Limit, empty?: string): Option =>
  ({ label, initial, min, max, whole: true, empty });
const decimal = (label: string, initial: number, min: Limit, max: Limit, step: number): Option =>
  ({ label, initial, min, max, whole: false, step });
const choice = (label: string, initial: string, choices: Record<string, string>): Option => ({ label, initial, choices });

// Unknown until the chosen features are built, which a run does before it asks for anything else.
const rows = (mva: MvaSlice) => builtOf(mva)?.n_rows ?? Infinity;
const columns = (mva: MvaSlice) => builtOf(mva)?.n_cols ?? Infinity;
const smallestClass = (mva: MvaSlice) => Math.min(...mva.supervised.classes.map((group) => group.row_ids.length));

const pureSpectra = whole("Number of components", 3, 2, (mva) => Math.min(rows(mva), columns(mva), 50));
const dimensions = whole("Dimensions", 2, 2, 3);
const clusterCount = (label: string, initial: number) => whole(label, initial, 2, (mva) => Math.min(rows(mva) - 1, 50));
const iterations = (initial: number) => whole("Most iterations", initial, 1, 100_000);
const trees = (initial: number) => whole("Trees", initial, 1, 5000);
const errorCost = decimal("C (cost of an error)", 1, 1e-5, 1e5, 0.1);

/** Every option by the name it has in the requests. */
const OPTIONS = {
  pca: { n_components: whole("Number of components", 5, 1, (mva) => Math.min(rows(mva) - 1, columns(mva), 50)) },
  nmf: {
    n_components: pureSpectra,
    nmf_init: choice("Start", "nndsvd", { nndsvd: "From the data (NNDSVD)", random: "Random" }),
    nmf_beta_loss: choice("Beta loss", "frobenius", { frobenius: "Frobenius", "kullback-leibler": "Kullback–Leibler" }),
    nmf_max_iter: iterations(500),
  },
  vca: { n_components: pureSpectra },
  mcr: { n_components: pureSpectra, mcr_max_iter: iterations(100), mcr_tol_err: decimal("Tolerance", 1e-6, 1e-15, 1, 1e-6) },
  umap: {
    umap_n_neighbors: whole("Neighbours", 15, 2, (mva) => rows(mva) - 1),
    umap_min_dist: decimal("Minimum distance", 0.1, 0, 1, 0.01),
    n_components: dimensions,
  },
  tsne: {
    tsne_perplexity: decimal("Perplexity", 30, 1, (mva) => Math.floor((10 * (rows(mva) - 1)) / 3) / 10, 1),
    n_components: dimensions,
    tsne_init: choice("Start", "pca", { pca: "PCA", random: "Random" }),
  },
  clusters: { k: clusterCount("Number of clusters", 3) },
  sweep: { k_min: clusterCount("From", 2), k_max: clusterCount("To", 10) },
  kmeans: {},
  gmm: {
    gmm_covariance_type: choice("Covariance", "full", {
      full: "Full", tied: "Tied", diag: "Diagonal", spherical: "Spherical",
    }),
  },
  agglomerative: {
    agglomerative_linkage: choice("Linkage", "ward", {
      ward: "Ward", average: "Average", complete: "Complete", single: "Single",
    }),
  },
  hdbscan: {
    hdbscan_min_cluster_size: whole("Spectra in the smallest cluster", 15, 2, (mva) => Math.floor(rows(mva) / 2)),
    hdbscan_min_samples: whole("Neighbours", null, 1, rows, "as the smallest cluster"),
    hdbscan_metric: choice("Distance", "euclidean", { euclidean: "Euclidean", manhattan: "Manhattan" }),
  },
  spectral: {},
  correlation: {
    method: choice("Method", "pearson", {
      pearson: "Pearson (linear)", spearman: "Spearman (rank)", kendall: "Kendall τ",
    }),
    fdr_correction: choice("Correction for many tests", "none", { none: "None", bh: "Benjamini–Hochberg (q values)" }),
  },
  plsda: { n_components: whole("Latent variables", 3, 1, (mva) => Math.min(rows(mva) - 2, columns(mva), 50)) },
  svm: {
    kernel: choice("Kernel", "rbf", { rbf: "RBF", linear: "Linear", poly: "Polynomial", sigmoid: "Sigmoid" }),
    C: errorCost,
  },
  random_forest: {
    n_estimators: trees(200),
    max_depth: whole("Depth of a tree", null, 1, 1000, "no limit"),
    min_samples_leaf: whole("Spectra per leaf", 1, 1, 1000),
  },
  logistic_regression: { C: errorCost, penalty: choice("Penalty", "l2", { l2: "L2", l1: "L1" }), max_iter: iterations(500) },
  knn: {
    n_neighbors: whole("Neighbours", 5, 1, (mva) => rows(mva) - 1),
    weights: choice("Votes", "uniform", { uniform: "All count the same", distance: "Closer ones count more" }),
    metric: choice("Distance", "euclidean", { euclidean: "Euclidean", manhattan: "Manhattan", cosine: "Cosine" }),
  },
  gradient_boosting: {
    n_estimators: trees(100),
    learning_rate: decimal("Learning rate", 0.1, 1e-4, 10, 0.01),
    max_depth: whole("Depth of a tree", 3, 1, 1000),
  },
  validation: {
    cv_folds: whole("Folds of the cross-validation", 5, 2, smallestClass),
    cv_repeats: whole("Repeats", 1, 1, 100),
  },
  permutation: { permutation_test: whole("Permutations", 100, 1, 10_000) },
};
export type Group = keyof typeof OPTIONS;

/** An option as the page shows it and the server gets it. */
export type Field = { name: string } & (
  | (ChoiceOption & { value: string })
  | (Omit<NumberOption, "min" | "max"> & { min: number; max: number; value: number | null })
);

const at = (limit: Limit, mva: MvaSlice) => (typeof limit === "function" ? limit(mva) : limit);

/** The options of a group with what the user chose. Where the present features or classes do not allow
 *  a number, it is the closest one that they do. */
export function fieldsOf(mva: MvaSlice, group: Group): Field[] {
  const chosen = mva.options[group] ?? {};
  return Object.entries<Option>(OPTIONS[group]).map(([name, option]) => {
    const value = chosen[name] === undefined ? option.initial : chosen[name];
    if ("choices" in option) return { ...option, name, value: value as string };
    const min = at(option.min, mva);
    const max = at(option.max, mva);
    return { ...option, name, min, max, value: value === null ? null : Math.max(Math.min(value as number, max), min) };
  });
}

const optionsOf = (mva: MvaSlice, group: Group): Record<string, OptionValue> =>
  Object.fromEntries(fieldsOf(mva, group).map(({ name, value }) => [name, value]));

// ---------------------------------------------------------------- preprocessing

export const ROW_NORMS: Record<RowNorm, Method> = {
  none: { label: "None", note: "The intensities are used as they are." },
  total_area: { label: "Total area", note: "Every spectrum is divided by the sum of its absolute values." },
  max: { label: "Maximum", note: "Every spectrum is divided by its largest absolute value." },
  vector: { label: "Vector norm", note: "Every spectrum is divided by the root of the sum of its squares." },
  snv: {
    label: "SNV",
    note: "The mean of every spectrum is subtracted, then it is divided by its standard deviation. Not for NMF, VCA and MCR-ALS.",
  },
  msc: { label: "MSC", note: "The offset and the slope that a spectrum has against the mean spectrum are removed." },
};
export const SCALINGS: Record<Scaling, Method> = {
  none: { label: "None", note: "Features with large numbers count more than the others." },
  autoscale: {
    label: "Autoscale",
    note: "Every feature is centred and divided by its standard deviation: all count the same, also those with only noise.",
  },
  pareto: {
    label: "Pareto",
    note: "Every feature is centred and divided by the root of its standard deviation: large ones count a little more.",
  },
};

/** Peak parameters have different units: they cannot be normalised together. */
export const canNormalise = (mva: MvaSlice) => mva.feature.mode !== "peak_params";

export const preprocessingOf = (mva: MvaSlice): MvaSlice["preprocessing"] =>
  canNormalise(mva) ? mva.preprocessing : { ...mva.preprocessing, row_norm: "none" };

export function preprocessingText(mva: MvaSlice): string {
  const { row_norm, scaling } = preprocessingOf(mva);
  return [ROW_NORMS[row_norm].label, SCALINGS[scaling].label].filter((label) => label !== "None").join(", then ")
    || "No preprocessing";
}

// ---------------------------------------------------------------- methods

export const DECOMPOSITIONS: Record<Decomposition, Method> = {
  pca: { label: "PCA", note: "The main differences between the spectra" },
  nmf: { label: "NMF", note: "Positive components and their amounts" },
  vca: { label: "VCA", note: "The purest spectra of the data" },
  mcr: { label: "MCR-ALS", note: "Pure spectra and their amounts" },
  umap: { label: "UMAP", note: "A picture with similar spectra side by side" },
  tsne: { label: "t-SNE", note: "The same kind of picture, drawn from the closest spectra" },
};
/** These describe a spectrum as a sum: they work on the intensities as they are, without scaling. */
export const isMixture = (method: Source) => ["nmf", "vca", "mcr"].includes(method);

export const CLUSTERINGS: Record<ClusterAlgorithm, string> = {
  kmeans: "K-means", gmm: "Gaussian mixture", agglomerative: "Hierarchical", hdbscan: "HDBSCAN", spectral: "Spectral",
};

export const CLASSIFIERS: Record<Classifier, Method> = {
  plsda: { label: "PLS-DA", note: "Shows which features separate the classes" },
  svm: { label: "SVM", note: "Draws the widest border between the classes" },
  random_forest: { label: "Random forest", note: "The vote of many decision trees" },
  logistic_regression: { label: "Logistic regression", note: "One weight per feature and class" },
  knn: { label: "k-NN", note: "Asks the most similar spectra" },
  gradient_boosting: { label: "Gradient boosting", note: "Trees that correct each other, slower" },
};

const LIBRARIES: Partial<Record<Decomposition | ClusterAlgorithm, keyof MvaCapabilities>> = {
  umap: "umap", mcr: "pymcr", hdbscan: "hdbscan",
};
/** The method needs a library that this installation does not have. */
export function isMissing(method: Decomposition | ClusterAlgorithm, capabilities: MvaCapabilities | undefined): boolean {
  const library = LIBRARIES[method];
  return !!library && capabilities?.[library] === false;
}

const CLASS_COLORS = [
  "#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2", "#ca8a04", "#db2777", "#4b5563", "#65a30d",
];
export const classColor = (index: number) => CLASS_COLORS[index % CLASS_COLORS.length];

// ---------------------------------------------------------------- requests

/** The map on screen: a request with it is ready to be sent, one without it says what was chosen. */
export interface MapNames {
  parameters: string[];
  peakNames: string[];
}

/** The chosen parameters. The ones that this map does not have are not on screen, and not sent. */
const chosenOf = (selected: string[], map?: MapNames) =>
  (map ? map.parameters.filter((p) => selected.includes(p)) : selected)
    .map((p) => ({ name: map ? parameterLabel(p, map.peakNames) : p, value: p }));

/** What the features are built from: only the choices that the mode uses. */
export function featureRequest({ feature: { mode, bands, peak_params } }: MvaSlice, map?: MapNames) {
  if (mode === "full_spectra") return { mode };
  if (mode === "peak_params") {
    const chosen = chosenOf(peak_params.selected, map);
    const labels = Object.fromEntries(chosen.map(({ name, value }) => [value, name]));
    return { mode, peak_params: { parameters: chosen.map(({ value }) => value), labels, derived: peak_params.derived } };
  }
  const { submode, aggregator, uniform, custom, keypoints } = bands;
  const limits = {
    uniform: { uniform_start: uniform.start, uniform_stop: uniform.stop, uniform_size: uniform.size },
    custom: { custom },
    keypoints: { keypoints },
  };
  return { mode, bands: { submode, aggregator, ...limits[submode] } };
}

const choicesOfFeatures = (mva: MvaSlice) => digest(JSON.stringify(featureRequest(mva)));

/** The features that are chosen now, if the server has them already. */
export function builtOf(mva: MvaSlice): MvaSlice["feature"]["built"] {
  const { built } = mva.feature;
  return built?.made_with === choicesOfFeatures(mva) ? built : null;
}

/** The same choices with their features. */
export const withFeatures = (mva: MvaSlice, features: MvaFeatures): MvaSlice =>
  ({ ...mva, feature: { ...mva.feature, built: { ...features, made_with: choicesOfFeatures(mva) } } });

/** What a result is called in a sentence. */
export function resultName(key: RunKey): string {
  if (key === "clustering") return "clusters";
  if (key === "supervised") return "classes";
  return key === "correlation" ? "correlation" : DECOMPOSITIONS[key].label;
}

/** The last result of a method. A job that is running, was stopped or failed leaves the one from before. */
export const resultOf = (mva: MvaSlice, key: RunKey) => mva.runs[key]?.result;

/** The chosen features, or the result whose scores are used instead of them. */
function input(mva: MvaSlice, source: Source, scaled: boolean) {
  if (source !== "features") return { source_model_id: resultOf(mva, source)?.id };
  const { row_norm, scaling } = preprocessingOf(mva);
  return {
    feature_matrix_id: builtOf(mva)?.feature_matrix_id,
    // Left out where it is not used: then a change of it does not make the result look outdated.
    preprocessing: scaled ? { row_norm, scaling } : { row_norm },
  };
}

/** What the features are compared with, by its name. Nothing: with each other. */
export const targetsOf = ({ correlation: { targets } }: MvaSlice, map?: MapNames) => [
  ...chosenOf(targets.selected, map),
  ...targets.derived.map(({ name, expression }) => ({ name, value: expression })),
];

/** What a method is run with. */
export function requestOf(mva: MvaSlice, key: RunKey, map?: MapNames): { path: string; body: object } {
  if (key === "correlation") {
    const { source } = mva.correlation;
    return { path: key, body: { ...input(mva, source, false), ...optionsOf(mva, key), targets: targetsOf(mva, map) } };
  }
  if (key === "clustering") {
    const { source, algorithm, sweep } = mva.clustering;
    const numbers = { ...optionsOf(mva, "clusters"), k_sweep_enabled: sweep, ...(sweep ? optionsOf(mva, "sweep") : {}) };
    return {
      path: "clustering",
      body: {
        ...input(mva, source, true), algorithm, ...optionsOf(mva, algorithm), ...(algorithm === "hdbscan" ? {} : numbers),
      },
    };
  }
  if (key === "supervised") {
    const { method, classes, permutation } = mva.supervised;
    const options = optionsOf(mva, method);
    return {
      path: "plsda",
      body: {
        ...input(mva, "features", true), method, ...(method === "plsda" ? options : { [method]: options }),
        ...optionsOf(mva, "validation"), ...(permutation ? optionsOf(mva, "permutation") : {}),
        classes: classes.map(({ name, row_ids }, i) => ({ name, row_ids, color: classColor(i) })),
      },
    };
  }
  const body = { ...input(mva, "features", !isMixture(key)), ...optionsOf(mva, key) };
  if (key === "pca") return { path: "pca", body };
  return { path: isMixture(key) ? "decomposition" : "embedding", body: { ...body, method: key } };
}

/** What it works on: the features, or the scores of another method. */
export const sourceOf = (mva: MvaSlice, key: RunKey): Source =>
  key === "clustering" || key === "correlation" ? mva[key].source : "features";

/** Stands for all the choices behind a result, the ones of its features first: as they are sent, and as they were
 *  made. How far a number can go depends on the features that are built at the moment, and those may be others. */
export function choicesOf(mva: MvaSlice, key: RunKey): string {
  const features = sourceOf(mva, key) === "features" ? choicesOfFeatures(mva) : "";
  return [mva, { ...mva, feature: { ...mva.feature, built: null } }].map((choices) =>
    features + digest(JSON.stringify({ ...requestOf(choices, key).body, feature_matrix_id: undefined }))).join(" ");
}

/** The same request again, or the same choices: both lead to the same result. */
const areSame = (some: string, others: string) =>
  some.split(" ").some((choices, place) => choices === others.split(" ")[place]);

/** The features or the settings have changed since the result was made. */
export function isOutdated(mva: MvaSlice, key: RunKey): boolean {
  const result = resultOf(mva, key);
  if (!result) return false;
  const source = sourceOf(mva, key);
  return !areSame(result.made_with, choicesOf(mva, key)) || (source !== "features" && isOutdated(mva, source));
}
