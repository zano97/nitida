/** What the page shows is what the server is asked for, and it is within the limits of the data. */
import { describe, expect, it } from "vitest";

import {
  builtOf, choicesOf, CLASSIFIERS, CLUSTERINGS, DECOMPOSITIONS, featureRequest, fieldsOf, isMissing, isOutdated,
  preprocessingText, requestOf, withFeatures, type Group,
} from "./methods";
import {
  INITIAL_MVA, type Classifier, type ClusterAlgorithm, type Decomposition, type MvaSlice, type RunKey, type SpectraClass,
} from "./state";

const features = {
  feature_matrix_id: "features-1", n_rows: 12, n_cols: 200, has_xy: true, n_left_out: 0, left_out: [], notes: [],
};
/** What the test chose, for twelve spectra of 200 points. */
const page = (changed: Partial<MvaSlice> = {}): MvaSlice => withFeatures({ ...INITIAL_MVA, ...changed }, features);
const classes: SpectraClass[] = [
  { name: "A", row_ids: [0, 1, 2, 3, 4, 5, 6], made_by: { parameter: "peak1_fwhm", below: 7 } }, { name: "B", row_ids: [7, 8, 9] },
];
const shown = (mva: MvaSlice, group: Group) =>
  Object.fromEntries(fieldsOf(mva, group).map(({ name, value }) => [name, value]));
const body = (mva: MvaSlice, key: RunKey) => requestOf(mva, key).body as Record<string, any>;

describe("the numbers", () => {
  it.each([
    ["pca", "n_components", 11],                    // of 12 spectra
    ["nmf", "n_components", 12],
    ["umap", "umap_n_neighbors", 11],
    ["tsne", "tsne_perplexity", 3.6],               // t-SNE compares with three times as many
    ["clusters", "k", 11],
    ["hdbscan", "hdbscan_min_cluster_size", 6],
    ["knn", "n_neighbors", 11],
    ["plsda", "n_components", 10],
    ["validation", "cv_folds", 3],                  // the smaller class has three
  ] as [Group, string, number][])("%s: %s is at most %d, on screen and in the request", (group, name, most) => {
    const mva = page({
      options: { [group]: { [name]: 1000 } }, supervised: { ...INITIAL_MVA.supervised, classes },
    });
    expect(fieldsOf(mva, group).find((field) => field.name === name)).toMatchObject({ value: most, max: most });
  });

  it("are never more than the features either", () => {
    const chosen: MvaSlice = { ...INITIAL_MVA, options: { pca: { n_components: 9 }, mcr: { n_components: 9 } } };
    const numbers = (mva: MvaSlice) => [body(mva, "pca").n_components, body(mva, "mcr").n_components];
    expect(numbers(withFeatures(chosen, { ...features, n_cols: 3 }))).toEqual([3, 3]);
    // Before they are built nobody knows how many there are.
    expect(numbers(chosen)).toEqual([9, 9]);
  });

  it("may be empty where the page says what applies then", () => {
    expect(shown(page(), "hdbscan")).toMatchObject({ hdbscan_min_samples: null });
    expect(shown(page({ options: { hdbscan: { hdbscan_min_samples: 4 } } }), "hdbscan").hdbscan_min_samples).toBe(4);
    expect(shown(page({ options: { hdbscan: { hdbscan_min_samples: null } } }), "hdbscan").hdbscan_min_samples).toBeNull();
  });
});

describe("a method is asked for with its own options only", () => {
  const input = ["feature_matrix_id", "preprocessing"];
  it.each([
    ["pca", "pca", ["n_components"]],
    ["nmf", "decomposition", ["method", "n_components", "nmf_init", "nmf_beta_loss", "nmf_max_iter"]],
    ["vca", "decomposition", ["method", "n_components"]],
    ["mcr", "decomposition", ["method", "n_components", "mcr_max_iter", "mcr_tol_err"]],
    ["umap", "embedding", ["method", "n_components", "umap_n_neighbors", "umap_min_dist"]],
    ["tsne", "embedding", ["method", "n_components", "tsne_perplexity", "tsne_init"]],
  ] as [Decomposition, string, string[]][])("%s", (method, path, options) => {
    expect(requestOf(page(), method).path).toBe(path);
    expect(Object.keys(body(page(), method)).sort()).toEqual([...input, ...options].sort());
  });

  it.each([
    ["kmeans", ["k"]], ["gmm", ["k", "gmm_covariance_type"]], ["agglomerative", ["k", "agglomerative_linkage"]],
    ["spectral", ["k"]], ["hdbscan", ["hdbscan_min_cluster_size", "hdbscan_min_samples", "hdbscan_metric"]],
  ] as [ClusterAlgorithm, string[]][])("%s", (algorithm, options) => {
    const once = page({ clustering: { source: "features", algorithm, sweep: false } });
    const many = page({ clustering: { source: "features", algorithm, sweep: true } });
    const own = [...input, "algorithm", ...options];
    // HDBSCAN finds the number of clusters by itself.
    const sweep = algorithm === "hdbscan" ? [] : ["k_sweep_enabled"];
    expect(Object.keys(body(once, "clustering")).sort()).toEqual([...own, ...sweep].sort());
    expect(Object.keys(body(many, "clustering")).sort())
      .toEqual([...own, ...sweep, ...(sweep.length ? ["k_min", "k_max"] : [])].sort());
  });

  it.each(Object.keys(CLASSIFIERS) as Classifier[])("%s", (method) => {
    const run = (permutation: boolean) => body(page({ supervised: { method, classes, permutation } }), "supervised");
    const { classes: sent, ...others } = run(false);
    // The colours of the figures are the ones of the list.
    expect(sent.map(({ color, ...group }: any) => group)).toEqual(classes.map(({ name, row_ids }) => ({ name, row_ids })));
    expect(new Set(sent.map((group: any) => group.color)).size).toBe(2);
    const own = method === "plsda" ? "n_components" : method;
    expect(Object.keys(others).sort()).toEqual([...input, "method", "cv_folds", "cv_repeats", own].sort());
    expect(run(true).permutation_test).toBe(100);
  });

  it("or with the scores of another result, which are used as they are", () => {
    // The last job of PCA was stopped: there are the scores of the one before.
    const runs = { pca: { id: "pca-2", made_with: "", result: { id: "pca-1", made_with: "" } } };
    const mva = page({ runs, clustering: { source: "pca", algorithm: "kmeans", sweep: false } });
    expect(body(mva, "clustering")).toEqual({ source_model_id: "pca-1", algorithm: "kmeans", k: 3, k_sweep_enabled: false });
  });
});

describe("the preprocessing", () => {
  const chosen = { row_norm: "vector", scaling: "pareto" } as const;

  it("goes with every method; the scaling only with the ones that use it", () => {
    const mva = page({ preprocessing: chosen });
    for (const key of ["pca", "umap", "tsne", "clustering", "supervised"] as RunKey[]) {
      expect(body(mva, key).preprocessing).toEqual(chosen);
    }
    for (const key of ["nmf", "vca", "mcr"] as RunKey[]) expect(body(mva, key).preprocessing).toEqual({ row_norm: "vector" });
    expect(body(mva, "correlation").preprocessing).toEqual({ row_norm: "vector" });
    expect(preprocessingText(mva)).toBe("Vector norm, then Pareto");
  });

  it("does not normalise peak parameters, and says so", () => {
    const mva = page({ preprocessing: chosen, feature: { ...INITIAL_MVA.feature, mode: "peak_params" } });
    expect(body(mva, "pca").preprocessing).toEqual({ row_norm: "none", scaling: "pareto" });
    expect(preprocessingText(mva)).toBe("Pareto");
    expect(preprocessingText({ ...mva, preprocessing: { ...chosen, scaling: "none" } })).toBe("No preprocessing");
  });
});

describe("the features", () => {
  const { feature } = INITIAL_MVA;

  it("are the ones that are chosen, or there are none yet", () => {
    const spectra = page();
    expect(builtOf(spectra)?.feature_matrix_id).toBe("features-1");
    const bands: MvaSlice = { ...spectra, feature: { ...spectra.feature, mode: "bands" } };
    expect(builtOf(bands)).toBeNull();
    expect(body(bands, "pca").feature_matrix_id).toBeUndefined();
    expect(builtOf({ ...bands, feature: { ...bands.feature, mode: "full_spectra" } })).toBe(spectra.feature.built);
  });

  it("are asked for with the limits of the chosen kind of band only", () => {
    const bands = {
      ...feature.bands, uniform: { start: 300, stop: 500, size: 20 }, custom: [{ min: 380, max: 390 }],
      keypoints: [{ shift: 384, tolerance: 5 }],
    };
    const request = (submode: "uniform" | "custom" | "keypoints") =>
      featureRequest(page({ feature: { ...feature, mode: "bands", bands: { ...bands, submode } } }));
    expect(request("uniform")).toEqual({
      mode: "bands", bands: { submode: "uniform", aggregator: "mean", uniform_start: 300, uniform_stop: 500, uniform_size: 20 },
    });
    expect(request("custom")).toEqual({ mode: "bands", bands: { submode: "custom", aggregator: "mean", custom: bands.custom } });
    expect(request("keypoints")).toEqual({
      mode: "bands", bands: { submode: "keypoints", aggregator: "mean", keypoints: bands.keypoints },
    });
  });

  it("have the names of the peaks, and nothing that this map does not have", () => {
    const peak_params = { selected: ["peak3_pos", "peak1_fwhm"], derived: [{ name: "ratio", expression: "peak1_amp / 2" }] };
    const mva = page({ feature: { ...feature, mode: "peak_params", peak_params } });
    const map = { parameters: ["peak1_pos", "peak1_fwhm"], peakNames: ["E2g"] };
    expect(featureRequest(mva, map)).toEqual({
      mode: "peak_params",
      peak_params: { parameters: ["peak1_fwhm"], labels: { peak1_fwhm: "E2g · FWHM" }, derived: peak_params.derived },
    });
    const targets = page({ correlation: { source: "features", targets: peak_params } });
    expect(requestOf(targets, "correlation", map)).toEqual({ path: "correlation", body: {
      feature_matrix_id: "features-1", preprocessing: { row_norm: "none" }, method: "pearson", fdr_correction: "none",
      targets: [{ name: "E2g · FWHM", value: "peak1_fwhm" }, { name: "ratio", value: "peak1_amp / 2" }],
    } });
  });
});

describe("a result is outdated", () => {
  const completed = (id: string, made_with: string) => ({ id, made_with, result: { id, made_with } });
  /** The page after these methods were run. */
  const after = (mva: MvaSlice, ...keys: RunKey[]): MvaSlice => ({
    ...mva, runs: Object.fromEntries(keys.map((key) => [key, completed(key, choicesOf(mva, key))])),
  });
  const mva = after(page({ supervised: { ...INITIAL_MVA.supervised, classes } }), "pca", "nmf", "clustering", "supervised");
  const outdated = (now: MvaSlice) => (Object.keys(now.runs) as RunKey[]).filter((key) => isOutdated(now, key));

  it("which is told by a few characters, however many spectra the classes have", () => {
    const many: SpectraClass[] = [0, 1].map((c) => ({ name: `${c}`, row_ids: Array.from({ length: 20_000 }, (_, i) => 2 * i + c) }));
    const made = choicesOf(page({ supervised: { ...INITIAL_MVA.supervised, classes: many } }), "supervised");
    expect(made).toMatch(/^[0-9a-f]{32} [0-9a-f]{32}$/);
    const [first, second] = many;
    const other = [first, { ...second, row_ids: [...second.row_ids.slice(0, -1), 40_001] }];
    expect(choicesOf(page({ supervised: { ...INITIAL_MVA.supervised, classes: other } }), "supervised")).not.toBe(made);
  });

  it("by other features, not by another number of the same ones", () => {
    expect(outdated(mva)).toEqual([]);
    expect(outdated({ ...mva, feature: { ...mva.feature, mode: "bands" } })).toEqual(["pca", "nmf", "clustering", "supervised"]);
    expect(outdated(withFeatures(mva, { ...features, feature_matrix_id: "features-2" }))).toEqual([]);
  });

  it("and not by the features that another method has built meanwhile, which limit the numbers on the page", () => {
    const many = after(page({ options: { pca: { n_components: 9 } } }), "pca");
    expect(outdated(withFeatures(many, { ...features, n_cols: 3 }))).toEqual([]);
    expect(outdated({ ...many, feature: { ...many.feature, built: null } })).toEqual([]);
  });

  it("and not once a number is again the one that was used, which the few spectra had limited", () => {
    const few = after(withFeatures(page(), { ...features, n_rows: 30 }), "tsne");       // 30 was chosen, 9.6 is the most
    const typed = (tsne_perplexity: number): MvaSlice => ({ ...few, options: { tsne: { tsne_perplexity } } });
    const used = (requestOf(few, "tsne").body as { tsne_perplexity: number }).tsne_perplexity;
    expect(used).toBeLessThan(10);
    expect([outdated(typed(5)), outdated(typed(used))]).toEqual([["tsne"], []]);
  });

  it("by the options that it was made with, and by no others", () => {
    expect(outdated({ ...mva, options: { pca: { n_components: 4 } } })).toEqual(["pca"]);
    expect(outdated({ ...mva, options: { vca: { n_components: 4 }, svm: { C: 3 } } })).toEqual([]);
    expect(outdated({ ...mva, preprocessing: { row_norm: "none", scaling: "none" } })).toEqual(["pca", "clustering", "supervised"]);
    expect(outdated({ ...mva, clustering: { ...mva.clustering, algorithm: "gmm" } })).toEqual(["clustering"]);
    expect(outdated({ ...mva, supervised: { ...mva.supervised, classes: classes.slice(0, 1) } })).toEqual(["supervised"]);
  });

  it("when the scores it was made from are", () => {
    const pca = after(page({
      clustering: { source: "pca", algorithm: "kmeans", sweep: false },
      correlation: { ...INITIAL_MVA.correlation, source: "pca" },
    }), "pca");
    const made: MvaSlice = { ...pca, runs: { ...pca.runs, ...after(pca, "clustering", "correlation").runs } };
    expect(outdated(made)).toEqual([]);
    expect(outdated({ ...made, options: { pca: { n_components: 4 } } })).toEqual(["pca", "clustering", "correlation"]);
    expect(outdated({ ...made, feature: { ...made.feature, mode: "bands" } })).toEqual(["pca", "clustering", "correlation"]);
    const again = { ...made, runs: { ...made.runs, pca: completed("pca-2", pca.runs.pca!.made_with) } };
    expect(outdated(again)).toEqual(["clustering", "correlation"]);
  });

  it("made from features begins with them; made from scores it says nothing about them", () => {
    const { made_with } = page().feature.built!;
    expect((["pca", "clustering", "correlation", "supervised"] as RunKey[]).map((key) => choicesOf(page(), key).startsWith(made_with)))
      .toEqual([true, true, true, true]);
    const scores = page({ clustering: { source: "pca", algorithm: "kmeans", sweep: false } });
    expect(choicesOf(scores, "clustering").startsWith(made_with)).toBe(false);
  });

  it("by what it was made with, not by a later job that did not get to its end", () => {
    const changed: MvaSlice = { ...mva, options: { pca: { n_components: 4 } } };
    const stopped = { ...mva.runs.pca!, id: "pca-2", made_with: choicesOf(changed, "pca") };
    expect(outdated({ ...changed, runs: { pca: stopped } })).toEqual(["pca"]);
    expect(outdated({ ...mva, runs: { pca: stopped } })).toEqual([]);
  });

  it("also for a correlation, whose targets are choices too", () => {
    const made = after(page(), "correlation");
    expect(outdated(made)).toEqual([]);
    expect(outdated({ ...made, preprocessing: { row_norm: "none", scaling: "none" } })).toEqual([]);
    for (const change of [
      { correlation: { ...made.correlation, targets: { selected: ["peak1_pos"], derived: [] } } },
      { options: { correlation: { method: "spearman" } } },
      { feature: { ...made.feature, mode: "bands" } },
    ] as Partial<MvaSlice>[]) expect(outdated({ ...made, ...change })).toEqual(["correlation"]);
  });
});

it("a method whose library is not installed is known", () => {
  const none = { umap: false, pymcr: false, hdbscan: false };
  const names = [...Object.keys(DECOMPOSITIONS), ...Object.keys(CLUSTERINGS)] as (Decomposition | ClusterAlgorithm)[];
  expect(names.filter((name) => isMissing(name, none))).toEqual(["mcr", "umap", "hdbscan"]);
  expect(names.filter((name) => isMissing(name, undefined))).toEqual([]);
});
