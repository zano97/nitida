// @vitest-environment jsdom
/** The tables keep the raw column names, so the workbook has to say which peak is which. */
import { cleanup, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  return {
    getDataInfo: vi.fn(), getMapResults: vi.fn(), getHeatmapPlot: vi.fn(), exportData: vi.fn(), exportFigure: vi.fn(),
    saveBlob: vi.fn(),
  };
});
vi.mock("@/api/map", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/api/visualization", () => server);
vi.mock("@/lib/saveFile", () => server);
vi.mock("@/components/ui/select", async () => (await import("./testing")).nativeSelect);

import { MapExportPanel } from "./MapExportPanel";
import { button, choose, dataInfo, encodedGrid, press, renderMap, results, run } from "./testing";
import { makePeak } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";

const semicolon = { delimiter: ";", decimal: "," };

beforeEach(async () => {
  Object.values(server).forEach((request) => request.mockReset());
  server.getDataInfo.mockResolvedValue(dataInfo);
  server.getMapResults.mockResolvedValue(results);
  server.getHeatmapPlot.mockResolvedValue({ data: [{ z: encodedGrid([382.5, 384.25], "1, 2") }], layout: {} });
  server.exportData.mockResolvedValue({ blob: new Blob(), filename: "nitida_map.xlsx" });
  server.exportFigure.mockResolvedValue({ blob: new Blob(), filename: "figure.html" });
  server.saveBlob.mockResolvedValue("cancelled");
  server.getMapResults.mockImplementation(async () => (
    { ...results, info: { ...run, rows: useAppStore.getState().peaks.map((row) => row.id) } }));
  // Named after the map was made.
  const peaks = [makePeak({ position: 383, width: 6, label: "E2g" }), makePeak({ position: 408, width: 7, label: "A1g" })];
  useAppStore.setState({
    peaks,
    fitMethod: "lmfit", peakShape: "lorentzian", useRigidConstraints: true, maxShift: null, csvDialect: "semicolon",
    mapParameter: "peak1_pos", mapQuantity: "E2g-id_pos", mapTyped: {}, heatmapMin: 382.8, heatmapMax: null,
  });
  renderMap(<MapExportPanel />);
  await waitFor(() => expect(button("All parameters (XLSX)").disabled).toBe(false));
});
afterEach(cleanup);

it("the workbook gets the names of the peaks", async () => {
  press("All parameters (XLSX)");
  await waitFor(() => expect(server.exportData).toHaveBeenCalledWith("excel", "all", undefined, semicolon, ["E2g", "A1g"]));
  await waitFor(() => expect(server.saveBlob).toHaveBeenCalledWith(expect.any(Blob), "nitida_map.xlsx"));
});

it("one parameter is the one on the map, or another chosen by its name, and is exported by its own", async () => {
  press("CSV");
  await waitFor(() => expect(server.exportData).toHaveBeenCalledWith("csv", "current", "peak1_pos", semicolon));
  await waitFor(() => expect(button("CSV").disabled).toBe(false));
  choose("Parameter", "peak2_fwhm");
  press("CSV");
  await waitFor(() => expect(server.exportData).toHaveBeenCalledWith("csv", "current", "peak2_fwhm", semicolon));
});

it("the figure is the one of the heatmap tab, with its colour range", async () => {
  await waitFor(() => expect(button("HTML").disabled).toBe(false));
  press("HTML");
  await waitFor(() => expect(server.exportFigure).toHaveBeenCalled());
  const [figure] = server.exportFigure.mock.calls[0];
  expect(figure.data[0]).toMatchObject({ zmin: 382.8, zmax: 384.25 });
  await waitFor(() => expect(server.saveBlob).toHaveBeenCalledWith(expect.any(Blob), "nitida_heatmap_peak1_pos.html"));
});
