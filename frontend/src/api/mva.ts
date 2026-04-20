import { api } from "./client";

// Keep types loose — strictness would couple tightly to backend Pydantic; we
// prefer to keep the compile-time contract thin.

export type MvaCapabilities = {
  sklearn: string | null;
  umap: boolean;
  pymcr: boolean;
  hdbscan: boolean;
  msgpack: boolean;
  asteval: boolean;
};

export type MvaPreprocessing = {
  scaling: string;
  row_norm: string;
  nan_policy: string;
  enforce_nonneg?: boolean;
};

export type FeatureMatrixRequest = {
  mode: "full_spectra" | "bands" | "peak_params";
  full_spectra?: { shift_grid?: { mode?: "auto" | "explicit"; grid_min?: number; grid_max?: number; grid_n?: number } };
  bands?: {
    submode: "uniform" | "custom" | "keypoints";
    aggregator: string;
    uniform_start?: number | null;
    uniform_stop?: number | null;
    uniform_width?: number | null;
    custom?: { id: string; min: number; max: number; name?: string }[];
    keypoints?: { shift: number; tolerance: number }[];
  };
  peak_params?: {
    parameters: string[];
    derived?: { id: string; name: string; expression: string }[];
  };
};

export type FeatureMatrixSummary = {
  feature_matrix_id: string;
  signature: string;
  n_rows: number;
  n_cols: number;
  nan_row_count: number;
  feature_axis: (number | string)[];
  feature_kind: "shift" | "band" | "param";
  preprocess_signature: string;
  data_mode: string;
  has_xy: boolean;
};

export type JobResponse = { job_id: string };

export type JobStatus = {
  job_id: string;
  status: "pending" | "running" | "completed" | "error";
  progress: number;
  message?: string;
  result?: Record<string, unknown>;
  error?: string;
};

export function getCapabilities() {
  return api.get<MvaCapabilities>("/mva/capabilities");
}

export function getReferenceSpectrum(kind: "mean" | "median" | "pixel" = "mean", index?: number) {
  const params: Record<string, unknown> = { kind };
  if (kind === "pixel" && index !== undefined) params.index = index;
  return api.get<{ shifts: number[]; intensities: number[]; kind: string }>(
    "/mva/reference-spectrum",
    params,
  );
}

export function buildFeatureMatrix(body: FeatureMatrixRequest) {
  return api.post<FeatureMatrixSummary>("/mva/feature-matrix/build", body);
}

export function runPCA(body: {
  feature_matrix_id: string;
  preprocessing: MvaPreprocessing;
  n_components: number;
  svd_solver?: string;
  random_state?: number;
}) {
  return api.post<JobResponse>("/mva/pca/run", body);
}

export function runDecomposition(body: {
  feature_matrix_id: string;
  method: "nmf" | "vca" | "mcr";
  preprocessing: MvaPreprocessing;
  n_components: number;
  [k: string]: unknown;
}) {
  return api.post<JobResponse>("/mva/decomposition/run", body);
}

export function runEmbedding(body: {
  feature_matrix_id: string;
  method: "umap" | "tsne";
  preprocessing: MvaPreprocessing;
  [k: string]: unknown;
}) {
  return api.post<JobResponse>("/mva/embedding/run", body);
}

export function runClustering(body: {
  feature_matrix_id: string;
  preprocessing: MvaPreprocessing;
  algorithm: "kmeans" | "gmm" | "agglomerative" | "hdbscan" | "spectral";
  source_kind?: "X" | "pca" | "umap" | "tsne";
  source_model_id?: string;
  n_dims?: number;
  k?: number;
  k_sweep_enabled?: boolean;
  k_min?: number;
  k_max?: number;
  [k: string]: unknown;
}) {
  return api.post<JobResponse>("/mva/clustering/run", body);
}

export function computeCorrelation(body: {
  feature_matrix_id: string;
  preprocessing: MvaPreprocessing;
  feature_source_kind?: string;
  feature_source_model_id?: string;
  feature_cols?: (number | string)[];
  targets: { id: string; name: string; kind: "raw_column" | "expression"; value: string }[];
  method: string;
  fdr_correction?: string;
}) {
  return api.post<{
    feature_names: string[];
    target_names: string[];
    correlation: number[][];
    p_values: number[][];
    q_values: number[][] | null;
  }>("/mva/correlation/compute", body);
}

export function runPLSDA(body: {
  feature_matrix_id: string;
  preprocessing: MvaPreprocessing;
  classes: { id: string; name: string; color?: string; row_ids: number[] }[];
  n_components: number;
  cv_folds: number;
  cv_stratified: boolean;
  cv_repeats: number;
  permutation_test?: number | null;
  random_state?: number;
}) {
  return api.post<JobResponse>("/mva/plsda/run", body);
}

export function getJobStatus(jobId: string) {
  return api.get<JobStatus>(`/mva/status/${jobId}`);
}

export function listModels() {
  return api.get<Array<{
    model_id: string;
    method: string;
    feature_matrix_sig: string;
    model_sig: string;
    created_at: number;
  }>>("/mva/models");
}

export function deleteModel(modelId: string) {
  return api.del(`/mva/models/${modelId}`);
}

export function getFigure(modelId: string, view: string) {
  // `silent: true` — it's normal for some view/method combinations to 404
  // while the user is navigating tabs; surfacing a toast for each one is noise.
  return api.get<{ data: unknown[]; layout: Record<string, unknown>; config?: Record<string, unknown> }>(
    `/mva/figure/${modelId}`,
    { view },
    { silent: true },
  );
}

export function getArray(modelId: string, name: string, format: "json" | "msgpack" = "json") {
  return api.get<{ data: number | number[] | number[][] }>(
    `/mva/arrays/${modelId}/${name}`,
    { format },
  );
}

export type ModelPointResponse = {
  marker: number;
  row_id: number;
  xy: [number, number] | null;
  shifts: number[];
  intensities: number[];
  method?: string;
  label?: number;
  scores?: number[];
  embedding?: number[];
  abundance?: number[];
};

export function getModelPoint(modelId: string, marker: number) {
  return api.get<ModelPointResponse>(`/mva/model/${modelId}/point`, { marker });
}

export function getModelPointByXY(modelId: string, x: number, y: number) {
  return api.get<ModelPointResponse>(`/mva/model/${modelId}/point-by-xy`, { x, y });
}

export function getModelLayout(modelId: string) {
  return api.get<{ xy: [number, number][] | null; n_points?: number }>(
    `/mva/model/${modelId}/layout`,
  );
}
