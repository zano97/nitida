// @vitest-environment jsdom
/** An empty field of the 3D surface is automatic, and no scale is made up. */
import type { QueryClient } from "@tanstack/react-query";
import { act, cleanup, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return {
    getDataInfo: vi.fn(), getMapResults: vi.fn(), getSurfacePlot: vi.fn(), getColorscales: vi.fn(),
    getCameraPresets: vi.fn(),
  };
});
vi.mock("@/api/map", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/api/visualization", () => ({ ...server, exportFigure: vi.fn() }));
vi.mock("@/components/charts/PlotlyChart", async () => (await import("./testing")).recordedChart);
vi.mock("@/components/ui/select", async () => (await import("./testing")).nativeSelect);

import { SurfacePanel } from "./SurfacePanel";
import { chart, choose, dataInfo, encodedGrid, nextMap, renderMap, results, type } from "./testing";
import { TURN_AND_ZOOM } from "@/lib/plotlyExport";
import { useAppStore } from "@/store/appStore";

const scene = { xaxis: { title: "X" }, yaxis: { title: "Y" }, zaxis: { title: "Z" }, camera: { eye: { x: 1, y: 1, z: 1 } } };
const colours = () => [chart.figure.data[0].cmin, chart.figure.data[0].cmax];
let client: QueryClient;

beforeEach(async () => {
  Object.values(server).forEach((request) => request.mockReset());
  chart.figure = undefined;
  server.getDataInfo.mockResolvedValue(dataInfo);
  server.getMapResults.mockResolvedValue(results);
  server.getColorscales.mockResolvedValue({ heatmap: ["Viridis"], surface: ["Viridis"] });
  server.getCameraPresets.mockResolvedValue({ presets: {} });
  server.getSurfacePlot.mockResolvedValue({
    data: [{ type: "surface", z: encodedGrid([800, NaN, 900, 1000], "2, 2") }], layout: { scene },
  });
  useAppStore.setState({ mapParameter: "peak1_amp", mapQuantity: null, surfaceCmin: null, surfaceCmax: null });
  client = renderMap(<SurfacePanel />);
  await waitFor(() => expect(chart.figure).toBeTruthy());
});
afterEach(cleanup);

it("the scales are the automatic ones while nothing is typed, and the fields show them", () => {
  expect(colours()).toEqual([undefined, undefined]);
  expect(chart.figure.layout.scene).toEqual(scene);
  expect(screen.getByText(TURN_AND_ZOOM)).toBeTruthy();
  const shown = ["Lowest colour", "Highest colour", "X min", "X max", "Y min", "Y max", "Z min", "Z max"].map(
    (label) => screen.getByLabelText<HTMLInputElement>(label).placeholder,
  );
  expect(shown).toEqual([
    "Auto: 800", "Auto: 1000", "Auto: 0", "Auto: 1.5", "Auto: 0", "Auto: 1", "Auto: 800", "Auto: 1000",
  ]);
});

it("one typed end is completed with the automatic one, and a wrong pair is not applied", () => {
  type("Highest colour", "950");
  type("Z min", "0");
  type("X max", "0.5");
  expect(colours()).toEqual([800, 950]);
  expect(chart.figure.layout.scene).toMatchObject({
    xaxis: { title: "X", range: [0, 0.5] }, yaxis: { title: "Y" }, zaxis: { title: "Z", range: [0, 1000] },
  });
  expect(chart.figure.layout.scene.yaxis.range).toBeUndefined();
  type("Highest colour", "700");
  expect(screen.getByRole("alert").textContent).toBe("Lowest colour must be below Highest colour. Not applied.");
  expect(colours()).toEqual([undefined, undefined]);
});

it("ranges typed for the heights are gone with them, the ones of the area stay", async () => {
  type("Highest colour", "950");
  type("Z min", "0");
  type("X max", "0.5");
  choose("Parameter", "peak1_pos");
  await waitFor(() => expect(server.getSurfacePlot).toHaveBeenCalledTimes(2));
  expect(useAppStore.getState().mapParameter).toBe("peak1_pos");       // for the other views too
  expect(colours()).toEqual([undefined, undefined]);
  expect(chart.figure.layout.scene.zaxis.range).toBeUndefined();
  expect(chart.figure.layout.scene.xaxis.range).toEqual([0, 0.5]);
});

it("ranges typed for a height stay with it when its peak has another number in the next map", async () => {
  type("Highest colour", "950");
  type("Z min", "0");
  type("Z max", "2000");
  server.getMapResults.mockResolvedValue(nextMap);
  await act(() => client.invalidateQueries({ queryKey: ["map", "results"] }));
  await waitFor(() => expect(server.getSurfacePlot.mock.lastCall![0].parameter).toBe("peak2_amp"));
  expect(colours()).toEqual([800, 950]);
  expect(chart.figure.layout.scene.zaxis.range).toEqual([0, 2000]);
});
