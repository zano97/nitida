// @vitest-environment jsdom
/** The page from the start of a map to its result: what was there stays until there is something new. */
import { QueryClient } from "@tanstack/react-query";
import { act, cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return {
    getDataInfo: vi.fn(), getFitResults: vi.fn(), getMapResults: vi.fn(), getMapStatus: vi.fn(),
    startMapAnalysis: vi.fn(), cancelMapAnalysis: vi.fn(), getPointParams: vi.fn(), getHeatmapPlot: vi.fn(),
    getFittedSpectrumPlot: vi.fn(), getColorscales: vi.fn(), rememberLastUsed: vi.fn(),
  };
});
const toast = vi.hoisted(() => ({ success: vi.fn(), info: vi.fn(), error: vi.fn() }));
vi.mock("@/api/map", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/api/fitting", () => server);
vi.mock("@/api/visualization", () => server);
vi.mock("@/store/presetStore", () => server);
vi.mock("sonner", () => ({ toast }));
vi.mock("@/components/charts/PlotlyChart", async () => (await import("@/components/map/testing")).recordedChart);
vi.mock("@/components/ui/select", async () => (await import("@/components/map/testing")).nativeSelect);

import { MapPage } from "./MapPage";
import { MapProgressWidget } from "@/components/layout/MapProgressWidget";
import {
  chart, dataInfo, encodedGrid, failedPixel, fittedPixel, lastFit, press, renderMap, results, run,
} from "@/components/map/testing";
import { makePeak } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import { useUiStore } from "@/store/uiStore";

const status = (state: string, progress = 0) => ({ job_id: "job-1", status: state, progress, message: null });
/** The page with the widget that every page has. */
const open = (client?: QueryClient) => renderMap(<><MapPage /><MapProgressWidget /></>, client);
const fitted = () => screen.getByText("Pixels fitted").parentElement?.textContent;

beforeEach(() => {
  [...Object.values(server), ...Object.values(toast)].forEach((call) => call.mockReset());
  server.getDataInfo.mockResolvedValue(dataInfo);
  server.getFitResults.mockResolvedValue(lastFit);
  server.getMapResults.mockResolvedValue(results);
  server.getMapStatus.mockResolvedValue({ job_id: null, status: "idle", progress: 0, message: null });
  server.startMapAnalysis.mockResolvedValue({ job_id: "job-1", message: "" });
  server.getHeatmapPlot.mockResolvedValue({ data: [{ z: encodedGrid([383, NaN], "1, 2") }], layout: {} });
  server.getColorscales.mockResolvedValue({ heatmap: ["Viridis"], surface: ["Viridis"] });
  server.getFittedSpectrumPlot.mockResolvedValue({ data: [], layout: {} });
  server.rememberLastUsed.mockResolvedValue(undefined);
  useUiStore.setState({ start: false });
  useAppStore.setState({
    peaks: [makePeak({ position: 383, width: 6, label: "E2g" }), makePeak({ position: 408, width: 7 })],
    fitMethod: "lmfit", peakShape: "lorentzian", useRigidConstraints: true, maxShift: null, mapParameter: null, mapQuantity: null,
  });
});
afterEach(cleanup);

describe("without a map to fit", () => {
  it.each([
    [{ loaded: false }, "Load a dataset first"],
    [{ data_mode: "single" as const }, "Map analysis not available"],
    [{ data_mode: "collection" as const }, "Map analysis not available"],
  ])("%o: the page says what is missing", async (info, title) => {
    server.getDataInfo.mockResolvedValue({ ...dataInfo, has_map_results: false, ...info });
    open();
    expect(await screen.findByText(title)).toBeTruthy();
    await waitFor(() => expect(screen.queryByRole("button", { name: /^Fit all/ })).toBeNull());
  });
});

it("an empty cell of the heatmap opens its pixel, with the reason", async () => {
  server.getPointParams.mockResolvedValue(failedPixel);
  open();
  await screen.findByText("1 pixel without a fit");
  await waitFor(() => expect(server.getHeatmapPlot).toHaveBeenCalled());
  chart.click({ x: 1.5, y: 1, z: undefined });
  const sheet = within(await screen.findByRole("dialog", { name: /^Pixel/ }));
  expect(await sheet.findByText("No fit for this pixel: the spectrum is flat")).toBeTruthy();
  expect(server.getPointParams).toHaveBeenCalledWith(1.5, 1);
  fireEvent.keyDown(sheet.getByRole("button", { name: "Refit this pixel" }), { key: "Escape" });
  expect(screen.queryByRole("dialog")).toBeNull();
});

it("a first map appears by itself when it is done, announced once", async () => {
  server.getDataInfo.mockResolvedValue({ ...dataInfo, has_map_results: false });
  open();
  await screen.findByText("Fit all 12 pixels");
  expect(screen.queryByText("Result")).toBeNull();
  server.getMapStatus.mockResolvedValueOnce(status("running", 0.5));
  server.getMapStatus.mockResolvedValue(status("completed", 1));
  server.getDataInfo.mockResolvedValue(dataInfo);
  press("Fit all 12 pixels");
  expect(await screen.findByText("Result")).toBeTruthy();
  expect(fitted()).toBe("Pixels fitted11of 12");
  expect(await screen.findByText("2D Heatmap")).toBeTruthy();
  expect(toast.success.mock.calls).toEqual([["Map analysis completed"]]);
});

/** The fit that a map with one peak left on the Fit page. */
const ofAMap = {
  ...lastFit, fit_context: { ...lastFit.fit_context, of_map: true },
  spec: { ...lastFit.spec, num_peaks: 1, peaks: lastFit.spec.peaks.slice(0, 1), labels: ["E2g"] },
};

it.each([
  ["it is asked for when there was none", null, 2],
  ["it is asked for again when a map left the one before", ofAMap, 2],
  ["the one of the user stays", lastFit, 1],
])("a map leaves the fit it began with on the Fit page: %s", async (_, before, asked) => {
  server.getDataInfo.mockResolvedValueOnce({ ...dataInfo, has_map_results: false });
  server.getFitResults.mockResolvedValueOnce(before);
  server.getMapStatus.mockResolvedValueOnce(status("running", 0.5));
  server.getMapStatus.mockResolvedValue(status("completed", 1));
  const client = open();
  expect(await screen.findByText("Result")).toBeTruthy();
  await waitFor(() => expect(client.getQueryData(["fitting", "results"])).toEqual(lastFit));
  expect(server.getFitResults).toHaveBeenCalledTimes(asked);
});

it("after a second map with other peaks the table is that of the fit", async () => {
  server.getFitResults.mockResolvedValueOnce(ofAMap);
  open();
  const changed = /^The peak table changed after the last fit/;
  await screen.findByText(changed);
  server.getMapStatus.mockResolvedValueOnce(status("running", 0.5));
  server.getMapStatus.mockResolvedValue(status("completed", 1));
  press("Fit all 12 pixels");
  await waitFor(() => expect(toast.success).toHaveBeenCalled());
  await waitFor(() => expect(screen.queryByText(changed)).toBeNull());
});

it("a map that ends behind the start page is there as well; the tabs announce it, with its name", async () => {
  useUiStore.setState({ start: true });
  server.getDataInfo.mockResolvedValueOnce({ ...dataInfo, has_map_results: false });
  server.getMapStatus.mockResolvedValueOnce(status("running", 0.5));
  server.getMapStatus.mockResolvedValue(status("completed", 1));
  open();
  expect(await screen.findByText("Result")).toBeTruthy();
  act(() => useUiStore.setState({ start: false }));
  expect(toast.success).not.toHaveBeenCalled();
});

it("a map that ended while its tab was being opened is there; one from before is no news", async () => {
  const client = (has_map_results: boolean) => {
    const made = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 120_000 } } });
    made.setQueryData(["data", "info"], { ...dataInfo, has_map_results });
    return made;
  };
  server.getMapStatus.mockResolvedValue(status("completed", 1));
  open(client(false));
  expect(await screen.findByText("Result")).toBeTruthy();
  expect(toast.success.mock.calls).toEqual([["Map analysis completed"]]);
  cleanup();
  open(client(true));
  expect(await screen.findByText("Result")).toBeTruthy();
  expect([server.getDataInfo, server.getMapResults, toast.success].map((call) => call.mock.calls.length)).toEqual([1, 2, 1]);
});

it("the map from before stays while a new one runs, and after it was cancelled", async () => {
  open();
  await screen.findByText("Result");
  server.getMapStatus.mockResolvedValue(status("running", 0.3));
  press("Fit all 12 pixels");
  expect(await screen.findByText(/It stays until this run ends/)).toBeTruthy();
  expect(fitted()).toBe("Pixels fitted11of 12");
  server.cancelMapAnalysis.mockResolvedValue({ cancelled: true });
  server.getMapStatus.mockResolvedValue(status("cancelled", 0.3));
  press("Cancel");
  expect(await screen.findByText(/The last run was cancelled/)).toBeTruthy();
  expect(fitted()).toBe("Pixels fitted11of 12");
  expect(server.getMapResults).toHaveBeenCalledTimes(1);
  expect(toast.info.mock.calls).toEqual([["Map analysis cancelled"]]);
});

it("a new map replaces the one from before, and an open pixel with it", async () => {
  server.getPointParams.mockResolvedValue(failedPixel);
  server.getMapStatus.mockResolvedValue(status("running", 0.9));
  open();
  await screen.findByText("Result");
  press("x 1.5, y 1");
  expect(await screen.findByText("No fit for this pixel: the spectrum is flat")).toBeTruthy();
  // The new map fitted this pixel too.
  server.getMapResults.mockResolvedValue({
    ...results, map_results_version: 3,
    info: { ...run, pixels_fitted: 12, pixels_failed: 0, failure_reasons: {}, failed_pixels: [], fitted_at: "2026-01-02T11:00:00+00:00" },
  });
  server.getPointParams.mockResolvedValue({ ...fittedPixel, r_squared: 0.998 });
  server.getMapStatus.mockResolvedValue(status("completed", 1));
  await waitFor(() => expect(fitted()).toBe("Pixels fitted12of 12"));
  expect(await screen.findByText("R² 0.9980")).toBeTruthy();
  expect(screen.queryByText(/No fit for this pixel/)).toBeNull();
});

it("a new map without the parameter on screen is never asked for it", async () => {
  useAppStore.getState().setMapParameter("peak2_amp");
  server.getMapStatus.mockResolvedValue(status("running", 0.9));
  open();
  await waitFor(() => expect(server.getHeatmapPlot).toHaveBeenCalledWith(expect.objectContaining({ parameter: "peak2_amp" })));
  server.getHeatmapPlot.mockClear();
  server.getMapResults.mockResolvedValue({
    ...results, available_parameters: ["peak1_pos", "peak1_amp"], formula_names: ["peak1_pos", "peak1_amp"], map_results_version: 3,
  });
  server.getMapStatus.mockResolvedValue(status("completed", 1));
  await waitFor(() => expect(server.getHeatmapPlot).toHaveBeenCalled());
  expect(server.getHeatmapPlot.mock.calls.map(([request]) => request.parameter)).toEqual(["peak1_pos"]);
});
