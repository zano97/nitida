// @vitest-environment jsdom
/** Clusters are made of what the panel says, with the options that the algorithm has. */
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return { getDataInfo: vi.fn(), buildFeatures: vi.fn(), runMethod: vi.fn(), getJob: vi.fn(), getPositions: vi.fn() };
});
vi.mock("@/api/mva", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/components/charts/PlotlyChart", async () => (await import("./testing")).recordedCharts);
vi.mock("@/components/ui/select", async () => (await import("./testing")).nativeSelect);

import type { MvaCapabilities } from "@/api/mva";
import { button, choose, press, renderMap, type } from "@/components/map/testing";
import { useAppStore } from "@/store/appStore";
import { ClusteringPanel } from "./ClusteringPanel";
import { choicesOf } from "./methods";
import { INITIAL_MVA } from "./state";
import { dataInfo, features } from "./testing";

const open = (capabilities?: MvaCapabilities) => renderMap(<ClusteringPanel capabilities={capabilities} />);
const sent = async (label: string) => {
  press(label);
  await waitFor(() => expect(server.runMethod).toHaveBeenCalled());
  return server.runMethod.mock.lastCall;
};
const field = (label: string) => screen.queryByLabelText<HTMLInputElement>(label);
const option = (name: RegExp) => screen.getByRole<HTMLOptionElement>("option", { name });

beforeEach(() => {
  Object.values(server).forEach((request) => request.mockReset());
  server.getDataInfo.mockResolvedValue({ ...dataInfo, has_map_results: false });
  server.runMethod.mockResolvedValue({ job_id: "clusters-1" });
  server.getJob.mockResolvedValue({ status: "running", message: "", error: null });
  server.buildFeatures.mockResolvedValue(features);
  useAppStore.setState({ mva: INITIAL_MVA });
});
afterEach(cleanup);

it("the features, and one number of clusters", async () => {
  open();
  type("Number of clusters", "4,4");
  // Not half a cluster: the field shows what is used.
  expect(field("Number of clusters")!.value).toBe("4");
  expect(field("From")).toBeNull();
  expect(await sent("Run K-means")).toEqual(["clustering", {
    feature_matrix_id: "features-1", preprocessing: { row_norm: "none", scaling: "autoscale" },
    algorithm: "kmeans", k: 4, k_sweep_enabled: false,
  }]);
});

it("several numbers of clusters to compare", async () => {
  open();
  fireEvent.click(screen.getByRole("checkbox"));
  type("To", "99");
  type("From", "3");
  expect((await sent("Run K-means"))![1]).toMatchObject({ k_sweep_enabled: true, k_min: 3, k_max: 10 });
  expect(field("To")!.value).toBe("10");                        // of 11 spectra
});

it("HDBSCAN finds the number of clusters by itself", async () => {
  open();
  choose("Algorithm", "hdbscan");
  expect([field("Number of clusters"), screen.queryByRole("checkbox")]).toEqual([null, null]);
  expect(field("Neighbours")!.placeholder).toBe("as the smallest cluster");
  type("Neighbours", "3");
  type("Neighbours", "");
  expect((await sent("Run HDBSCAN"))![1]).toMatchObject({ hdbscan_min_cluster_size: 5, hdbscan_min_samples: null });
});

it("an algorithm that is not installed cannot be chosen", () => {
  open({ umap: true, pymcr: true, hdbscan: false });
  expect([option(/^HDBSCAN/).disabled, option(/^K-means/).disabled]).toEqual([true, false]);
});

it("the scores of a method, once it has a result", async () => {
  open();
  expect(option(/^PCA/).textContent).toBe("PCA (not run yet)");
  expect(option(/^PCA/).disabled).toBe(true);

  const { setMva } = useAppStore.getState();
  const runPca = (id: string, status: string) => {
    server.getJob.mockResolvedValue({ status, message: "", error: null });
    act(() => setMva({ runs: { pca: { id, made_with: choicesOf(useAppStore.getState().mva, "pca") } } }));
  };
  runPca("pca-1", "running");
  expect([option(/^PCA/).textContent, option(/^PCA/).disabled]).toEqual(["PCA", false]);
  choose("Made from", "pca");
  expect(await screen.findByText("PCA is still running.")).toBeTruthy();
  expect(button("Run K-means").disabled).toBe(true);

  server.getJob.mockResolvedValue({ status: "completed", message: "", error: null });
  await waitFor(() => expect(button("Run K-means").disabled).toBe(false));
  // The scores are used as they are: there is no preprocessing to send.
  expect(await sent("Run K-means")).toEqual(["clustering", {
    source_model_id: "pca-1", algorithm: "kmeans", k: 3, k_sweep_enabled: false,
  }]);
  expect(server.buildFeatures).not.toHaveBeenCalled();
  act(() => setMva({ options: { pca: { n_components: 2 } } }));
  expect(option(/^PCA/).textContent).toBe("PCA (with earlier settings)");

  // A run with these settings that is stopped changes nothing: the scores from before are still there.
  server.runMethod.mockClear();
  runPca("pca-2", "running");
  expect(await screen.findByText("PCA is still running.")).toBeTruthy();
  server.getJob.mockResolvedValue({ status: "cancelled", message: "", error: null });
  await waitFor(() => expect(screen.queryByText("PCA is still running.")).toBeNull());
  expect(option(/^PCA/).textContent).toBe("PCA (with earlier settings)");
  await waitFor(() => expect(button("Run K-means").disabled).toBe(false));
  expect((await sent("Run K-means"))![1]).toMatchObject({ source_model_id: "pca-1" });
});

it("the scores of a method that has no result any more: the page says what to do", async () => {
  useAppStore.getState().setMva({ clustering: { source: "umap" } });
  open();
  expect(await screen.findByText("Run UMAP on the Components tab first, or choose the features.")).toBeTruthy();
  expect(button("Run K-means").disabled).toBe(true);
});
