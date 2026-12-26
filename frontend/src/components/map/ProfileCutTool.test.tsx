// @vitest-environment jsdom
/** A cut goes through the map, and a mean says which pixels it is made of. */
import type { QueryClient } from "@tanstack/react-query";
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return { getDataInfo: vi.fn(), getMapResults: vi.fn(), getProfileCutPlot: vi.fn(), getHeatmapPlot: vi.fn() };
});
vi.mock("@/api/map", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/api/visualization", () => server);
vi.mock("@/components/charts/PlotlyChart", async () => (await import("./testing")).recordedChart);
vi.mock("@/components/ui/select", async () => (await import("./testing")).nativeSelect);

import { ProfileCutTool } from "./ProfileCutTool";
import { button, chart, choose, dataInfo, nextMap, press, renderMap, results, type } from "./testing";
import { useAppStore } from "@/store/appStore";

/** The request that the chart on screen is the answer to. */
const shown = () => chart.figure?.data[0].request;
const shows = (request: object) => waitFor(() => expect(shown()).toMatchObject(request));
let client: QueryClient;

beforeEach(async () => {
  Object.values(server).forEach((request) => request.mockReset());
  server.getDataInfo.mockResolvedValue(dataInfo);
  server.getMapResults.mockResolvedValue(results);
  server.getProfileCutPlot.mockImplementation(async (request) => ({ data: [{ request }], layout: {} }));
  server.getHeatmapPlot.mockResolvedValue({ data: [{ type: "heatmap", z: [[1]] }], layout: {} });
  chart.figure = undefined;
  useAppStore.setState({ mapParameter: null, mapQuantity: null });
  client = renderMap(<ProfileCutTool />);
  await shows({ parameter: "peak1_pos" });
});
afterEach(cleanup);

it("the cut starts in the middle, and goes from one line of pixels to another", async () => {
  await shows({ mode: "vertical", coord: 1 });
  type("X position (μm)", "0.6");
  await shows({ coord: 0.5 });
  expect(screen.getByRole<HTMLInputElement>("textbox", { name: "X position (μm)" }).value).toBe("0.5");
  type("X position (μm)", "99");
  await shows({ coord: 1.5 });
  fireEvent.keyDown(screen.getByRole("slider", { name: "X position (μm)" }), { key: "Home" });
  await shows({ coord: 0 });
  fireEvent.keyDown(screen.getByRole("slider"), { key: "ArrowRight" });
  await shows({ coord: 0.5 });
  fireEvent.click(screen.getByLabelText("Horizontal cut (fixed Y)"));
  await shows({ mode: "horizontal", coord: 0.5 });
  type("Y position (μm)", "-3");
  await shows({ mode: "horizontal", coord: 0 });
});

it("shows the quantity of the other views of the map, and they show the one chosen here", async () => {
  cleanup();
  useAppStore.getState().setMapParameter("peak2_amp");
  renderMap(<ProfileCutTool />);
  await shows({ parameter: "peak2_amp" });
  choose("Parameter", "peak2_fwhm");
  await shows({ parameter: "peak2_fwhm" });
  expect(useAppStore.getState().mapParameter).toBe("peak2_fwhm");
});

it("leaves out the pixels where the peak is not above the noise, like the map", async () => {
  await shows({ hide_noise: false });
  fireEvent.click(screen.getByLabelText(/not above the noise/));
  await shows({ hide_noise: true });
  expect(useAppStore.getState().hideNoise).toBe(true);
  useAppStore.getState().setHideNoise(false);
});

it("a mean uses all the pixels until the user chooses some", async () => {
  fireEvent.click(screen.getByLabelText("Mean profile along X"));
  await shows({ mode: "mean_y" });
  expect(shown()).not.toHaveProperty("coord");
  expect(shown()).not.toHaveProperty("x_range");

  fireEvent.click(screen.getByLabelText("Use only some of the pixels"));
  expect(screen.getByText("Area: the whole map")).toBeTruthy();
  press("Choose on the map");
  await waitFor(() => expect(chart.figure?.data[0].type).toBe("heatmap"));
  expect(button("Use this area").disabled).toBe(true);
  // Beside the map, where the chart can be moved to, there is no pixel to choose.
  chart.clickBeside({ x: -3, y: 0 });
  expect(chart.figure.layout.shapes).toEqual([]);
  // From the lower right corner to the upper left one.
  chart.click({ x: 1.5, y: 0 });
  // The mark comes with a new figure, on which Plotly keeps the zoom only for the same uirevision.
  expect(chart.figure.layout.uirevision).toBe("map");
  // Around whole pixels, which are half a micrometre wide.
  expect(chart.figure.layout.shapes[0]).toMatchObject({ x0: 1.25, x1: 1.75, y0: -0.25, y1: 0.25 });
  chart.click({ x: 0.5, y: 1 });
  expect(chart.figure.layout.shapes[0]).toMatchObject({ x0: 0.25, x1: 1.75, y0: -0.25, y1: 1.25 });
  press("Use this area");
  expect(screen.getByText("Area: x 0.5 to 1.5 μm, y 0 to 1 μm")).toBeTruthy();
  await shows({ x_range: [0.5, 1.5], y_range: [0, 1] });

  type("Lowest value used", "380");
  await shows({ x_range: [0.5, 1.5], value_min: 380 });
  // Upside down: marked, and neither of the two is used.
  type("Highest value used", "370");
  expect(screen.getByRole("alert").textContent).toBe("Lowest value used must be below Highest value used. Not applied.");
  await waitFor(() => expect(shown().value_min).toBeUndefined());
  expect(shown().value_max).toBeUndefined();

  // Limits typed for a position would leave no pixel of a height.
  type("Highest value used", "390");
  await shows({ value_min: 380, value_max: 390 });
  choose("Parameter", "peak1_amp");
  await shows({ parameter: "peak1_amp", x_range: [0.5, 1.5] });
  expect(shown().value_min).toBeUndefined();
  expect(shown().value_max).toBeUndefined();
});

it("the values typed for a position stay with it when its peak has another number in the next map", async () => {
  fireEvent.click(screen.getByLabelText("Mean profile along X"));
  fireEvent.click(screen.getByLabelText("Use only some of the pixels"));
  type("Lowest value used", "380");
  type("Vertical axis from", "381");
  await shows({ parameter: "peak1_pos", value_min: 380 });
  server.getMapResults.mockResolvedValue(nextMap);
  await act(() => client.invalidateQueries({ queryKey: ["map", "results"] }));
  await shows({ parameter: "peak2_pos", value_min: 380 });
  expect(chart.figure.layout.yaxis.range).toEqual([381, null]);
});

it("an axis end left empty stays automatic", async () => {
  type("Vertical axis from", "380");
  expect(chart.figure.layout.yaxis.range).toEqual([380, null]);
  expect(chart.figure.layout.xaxis.range).toEqual([null, null]);
  type("Vertical axis to", "370");
  expect(screen.getByRole("alert").textContent).toBe("Vertical axis from must be below Vertical axis to. Not applied.");
  expect(chart.figure.layout.yaxis.range).toEqual([null, null]);
});
