// @vitest-environment jsdom
/** The colours of the heatmap mean what its Min and Max fields say. */
import type { QueryClient } from "@tanstack/react-query";
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return {
    getDataInfo: vi.fn(), getMapResults: vi.fn(), getHeatmapPlot: vi.fn(), getColorscales: vi.fn(),
    calculateCustomParameter: vi.fn(), removeCustomParameter: vi.fn(),
  };
});
vi.mock("@/api/map", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/api/visualization", () => server);
vi.mock("@/components/charts/PlotlyChart", async () => (await import("./testing")).recordedChart);
vi.mock("@/components/ui/select", async () => (await import("./testing")).nativeSelect);

import { HeatmapPanel } from "./HeatmapPanel";
import { chart, choose, dataInfo, encodedGrid, press, renderMap, results, type } from "./testing";
import { makePeak } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import type { MapResultsResponse } from "@/types/api";

const onPixelClick = vi.fn();
const open = async () => {
  const client = renderMap(<HeatmapPanel onPixelClick={onPixelClick} />);
  await waitFor(() => expect(chart.figure).toBeTruthy());
  return client;
};
const placeholder = (label: string) => screen.getByLabelText<HTMLInputElement>(label).placeholder;
const colours = () => [chart.figure.data[0].zmin, chart.figure.data[0].zmax];

beforeEach(() => {
  Object.values(server).forEach((request) => request.mockReset());
  onPixelClick.mockReset();
  chart.figure = undefined;
  server.getDataInfo.mockResolvedValue(dataInfo);
  server.getMapResults.mockResolvedValue(results);
  server.getColorscales.mockResolvedValue({ heatmap: ["Viridis"], surface: ["Viridis"] });
  // One pixel has no fit: a gap.
  server.getHeatmapPlot.mockResolvedValue({
    data: [{ type: "heatmap", x: [0, 0.5], y: [0, 0.5], z: encodedGrid([382.5, 383, NaN, 384.25], "2, 2") }], layout: {},
  });
  useAppStore.setState({
    peaks: [makePeak({ position: 383, width: 6, label: "E2g" }), makePeak({ position: 408, width: 7 })],
    fitMethod: "lmfit", peakShape: "lorentzian", useRigidConstraints: true, maxShift: null,
    mapParameter: "peak1_pos", mapQuantity: "E2g-id_pos", mapTyped: {}, heatmapMin: null, heatmapMax: null, hideNoise: false,
    heatmapLabels: { title: "", colorbarLabel: "", xLabel: "X", yLabel: "Y" },
  });
});
afterEach(cleanup);

describe("the colour range", () => {
  it("is automatic while nothing is typed, and the fields show which one that is", async () => {
    await open();
    expect(colours()).toEqual([undefined, undefined]);
    expect([placeholder("Min value"), placeholder("Max value")]).toEqual(["Auto: 382.5", "Auto: 384.25"]);
    expect(screen.getByLabelText<HTMLInputElement>("Min value").value).toBe("");
  });

  it("with one end typed keeps the automatic other one", async () => {
    await open();
    type("Min value", "382,8");
    expect(colours()).toEqual([382.8, 384.25]);
    type("Min value", "");
    expect(colours()).toEqual([undefined, undefined]);
    // The colours are changed here: the server is not asked again.
    expect(server.getHeatmapPlot).toHaveBeenCalledTimes(1);
  });

  it("can leave out outliers, and go back to all the values", async () => {
    const flake = Array.from({ length: 99 }, (_, i) => 384 + (i % 11) / 10);
    server.getHeatmapPlot.mockResolvedValue({
      data: [{ type: "heatmap", z: encodedGrid([...flake, 395], "10, 10") }], layout: {},
    });
    await open();
    expect(placeholder("Max value")).toBe("Auto: 395");
    press("Leave out 1 outlier");
    expect(colours()).toEqual([384, 385]);
    expect(screen.getByLabelText<HTMLInputElement>("Max value").value).toBe("385");
    press("Back to automatic");
    expect(colours()).toEqual([undefined, undefined]);
  });

  it("that is upside down is marked and not applied", async () => {
    await open();
    type("Min value", "390");
    expect(screen.getByRole("alert").textContent).toBe("Min value must be below Max value. Not applied.");
    expect(screen.getByLabelText("Max value").getAttribute("aria-invalid")).toBe("true");
    expect(colours()).toEqual([undefined, undefined]);
    type("Max value", "400");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(colours()).toEqual([390, 400]);
  });

  it("typed for one parameter does not colour another one, its names do not stand on it, and both come back", async () => {
    useAppStore.getState().setHeatmapLabels({ title: "Strain", colorbarLabel: "Shift", xLabel: "X (mm)" });
    await open();
    type("Min value", "382.8");
    choose("Parameter", "peak2_amp");
    await waitFor(() => expect(server.getHeatmapPlot).toHaveBeenCalledTimes(2));
    expect(useAppStore.getState()).toMatchObject({
      mapParameter: "peak2_amp", heatmapMin: null, heatmapMax: null,
      heatmapLabels: { title: "", colorbarLabel: "", xLabel: "X (mm)" },
    });
    choose("Parameter", "peak1_pos");
    expect(screen.getByLabelText<HTMLInputElement>("Min value").value).toBe("382.8");
    expect(useAppStore.getState().heatmapLabels.title).toBe("Strain");
  });

  describe("follows its quantity to the next map", () => {
    /** A map of these peaks, and with these formulas of the user. */
    let version = 10;
    const map = (peak_ids: string[], own_formulas: Record<string, string> = {}): MapResultsResponse => ({
      ...results, own_formulas, map_results_version: ++version,
      available_parameters: [
        ...peak_ids.flatMap((_, i) => [`peak${i + 1}_pos`, `peak${i + 1}_amp`]), "ratio_p1_p2", ...Object.keys(own_formulas),
      ],
      info: { ...results.info!, peak_ids },
    });
    const show = async (client: QueryClient, next: MapResultsResponse) => {
      server.getMapResults.mockResolvedValue(next);
      const drawings = server.getHeatmapPlot.mock.calls.length;
      await act(() => client.invalidateQueries({ queryKey: ["map", "results"] }));
      await waitFor(() => expect(server.getHeatmapPlot.mock.calls.length).toBeGreaterThan(drawings));
    };
    const typeFor = async (parameter: string, title: string) => {
      choose("Parameter", parameter);
      type("Min value", "408");
      type("Max value", "410");
      act(() => useAppStore.getState().setHeatmapLabels({ title }));
      await waitFor(() => expect(drawn()).toEqual([408, 410, title]));
    };
    const drawn = () => [...colours(), useAppStore.getState().heatmapLabels.title];
    const automatic = [undefined, undefined, ""];

    it("where the peak has another number", async () => {
      server.getMapResults.mockResolvedValue(map(["E2g", "A1g", "2LA"]));
      const client = await open();
      await typeFor("peak2_pos", "Position of A1g");
      choose("Parameter", "peak1_amp");
      await show(client, map(["A1g", "2LA"]));                // the first peak is left out
      choose("Parameter", "peak2_pos");
      await waitFor(() => expect(server.getHeatmapPlot.mock.lastCall![0].parameter).toBe("peak2_pos"));
      expect(drawn()).toEqual(automatic);
      choose("Parameter", "peak1_pos");
      await waitFor(() => expect(drawn()).toEqual([408, 410, "Position of A1g"]));
    });

    it("and stays on screen under its new number, as long as the map has it", async () => {
      const asked = () => server.getHeatmapPlot.mock.lastCall![0].parameter;
      server.getMapResults.mockResolvedValue(map(["E2g", "A1g", "2LA"]));
      const client = await open();
      await typeFor("peak2_pos", "Position of A1g");
      const before = server.getHeatmapPlot.mock.calls.length;
      await show(client, map(["A1g", "2LA"]));
      expect(server.getHeatmapPlot.mock.calls.slice(before).map(([request]) => request.parameter)).toEqual(["peak1_pos"]);
      expect(drawn()).toEqual([408, 410, "Position of A1g"]);
      // Without that peak: the same number, without what was typed for the other one.
      await show(client, map(["E2g", "2LA"]));
      await waitFor(() => expect(drawn()).toEqual(automatic));
      expect(asked()).toBe("peak1_pos");
      expect(screen.getByLabelText<HTMLSelectElement>("Parameter").value).toBe("peak1_pos");
    });

    it("and not its name to another formula", async () => {
      // Every object of JavaScript has a "constructor".
      server.getMapResults.mockResolvedValue(map(["E2g", "A1g"], { mine: "peak1_amp / peak2_amp", constructor: "peak1_amp" }));
      const client = await open();
      await typeFor("mine", "I(E2g) / I(A1g)");
      choose("Parameter", "constructor");
      await waitFor(() => expect(drawn()).toEqual(automatic));
      choose("Parameter", "mine");
      await waitFor(() => expect(drawn()).toEqual([408, 410, "I(E2g) / I(A1g)"]));
      await show(client, map(["A1g", "E2g"], { mine: "peak2_amp / peak1_amp" }));             // the same one
      expect(drawn()).toEqual([408, 410, "I(E2g) / I(A1g)"]);
      await show(client, map(["A1g", "E2g"], { mine: "peak2_pos - peak1_pos" }));
      await waitFor(() => expect(drawn()).toEqual(automatic));
    });

    it("also where the engine had to say its formula in other words", async () => {
      // The name is only a name, whatever is in it.
      server.getMapResults.mockResolvedValue(map(["E2g", "A1g"], { "I ratio_p1_p2 of peak1_amp": "ratio_p1_p2 * 100" }));
      const client = await open();
      await typeFor("I ratio_p1_p2 of peak1_amp", "I(E2g) / I(A1g), %");
      await show(client, map(["2LA", "E2g", "A1g"], { "I ratio_p1_p2 of peak1_amp": "ratio_p2_p3 * 100" }));
      expect(drawn()).toEqual([408, 410, "I(E2g) / I(A1g), %"]);
      await show(client, map(["A1g", "E2g"], { "I ratio_p1_p2 of peak1_amp": "(peak2_amp / peak1_amp) * 100" }));
      expect(drawn()).toEqual([408, 410, "I(E2g) / I(A1g), %"]);
      // Typed again for two other peaks it is another quantity, with the same text.
      await show(client, map(["A1g", "2LA"], { "I ratio_p1_p2 of peak1_amp": "(peak2_amp / peak1_amp) * 100" }));
      await waitFor(() => expect(drawn()).toEqual(automatic));
    });

    it("and the ratio of two heights is another quantity upside down", async () => {
      server.getMapResults.mockResolvedValue(map(["E2g", "A1g"]));
      const client = await open();
      await typeFor("ratio_p1_p2", "I(E2g) / I(A1g)");
      await show(client, map(["A1g", "E2g"]));
      await waitFor(() => expect(drawn()).toEqual(automatic));
    });
  });

  it("typed for a parameter that the new map does not have goes away with it", async () => {
    useAppStore.setState({ mapParameter: "peak3_pos", mapQuantity: "3_pos", heatmapMin: 440, heatmapMax: 460 });
    await open();
    expect(useAppStore.getState()).toMatchObject({ mapParameter: "peak1_pos", heatmapMin: null, heatmapMax: null });
    expect(colours()).toEqual([undefined, undefined]);
  });
});

it("parameters are called by the names of the peaks, and asked for by their own", async () => {
  await open();
  const names = [...screen.getByLabelText<HTMLSelectElement>("Parameter").options].map((option) => option.text);
  expect(names).toEqual([
    "E2g · position", "E2g · height", "E2g · FWHM", "Peak 2 · position", "Peak 2 · height", "Peak 2 · FWHM",
    "Reduced χ²", "R²", "E2g / Peak 2 · height ratio",
  ]);
  // The colour bar says what is shown: a title that says it again is only drawn when typed.
  expect(server.getHeatmapPlot.mock.calls[0][0]).toMatchObject({
    parameter: "peak1_pos", title: "", colorbar_label: "E2g · position (cm⁻¹)",
  });
});

it("pixels where the peak is not above the noise can be left out, and stay so for the other parameters", async () => {
  await open();
  expect(server.getHeatmapPlot.mock.calls[0][0].hide_noise).toBe(false);
  fireEvent.click(screen.getByLabelText(/not above the noise/));
  await waitFor(() => expect(server.getHeatmapPlot.mock.lastCall![0]).toMatchObject({ hide_noise: true }));
  choose("Parameter", "peak2_pos");
  await waitFor(() => expect(server.getHeatmapPlot.mock.lastCall![0]).toMatchObject({
    parameter: "peak2_pos", hide_noise: true,
  }));
});

it("a parameter the user has just made is the one on screen", async () => {
  await open();
  press("Add custom parameter");
  press("Peak 2 − E2g · distance");
  server.calculateCustomParameter.mockResolvedValue({ parameter: "Custom", map_results_version: 3 });
  server.getMapResults.mockResolvedValue({
    ...results, available_parameters: [...results.available_parameters, "Custom"], map_results_version: 3,
  });
  press("Calculate");
  await waitFor(() => expect(server.getHeatmapPlot.mock.lastCall![0].parameter).toBe("Custom"));
  expect(screen.getByLabelText<HTMLSelectElement>("Parameter").value).toBe("Custom");
});

it("a parameter removed while it is on screen is not asked for again", async () => {
  server.getMapResults.mockResolvedValue({
    ...results, available_parameters: [...results.available_parameters, "Custom"],
    formula_names: [...results.formula_names, "Custom"], own_formulas: { Custom: "peak2_pos - peak1_pos" },
  });
  await open();
  choose("Parameter", "Custom");
  await waitFor(() => expect(server.getHeatmapPlot.mock.lastCall![0].parameter).toBe("Custom"));
  const before = server.getHeatmapPlot.mock.calls.length;
  server.removeCustomParameter.mockResolvedValue({ map_results_version: 3 });
  let answer = (_: unknown) => undefined as void;
  server.getMapResults.mockReturnValue(new Promise((resolve) => { answer = resolve; }));
  press("Add custom parameter");
  press("Remove Custom");
  await waitFor(() => expect(server.getHeatmapPlot.mock.calls.length).toBeGreaterThan(before));
  answer({ ...results, map_results_version: 3 });
  await waitFor(() => expect(screen.queryByText(/^Yours/)).toBeNull());
  expect(server.getHeatmapPlot.mock.calls.slice(before).map(([asked]) => asked.parameter)).not.toContain("Custom");
  expect(screen.getByLabelText<HTMLSelectElement>("Parameter").value).toBe("peak1_pos");
});

it("the zoom stays when a pixel, the colours or the parameter change", async () => {
  await open();
  const { uirevision } = chart.figure.layout;
  expect(uirevision).toBeTruthy();
  choose("Parameter", "peak2_amp");
  await waitFor(() => expect(server.getHeatmapPlot).toHaveBeenCalledTimes(2));
  expect(chart.figure.layout.uirevision).toBe(uirevision);
});

it("a click on a cell opens its pixel, also one without a fit; a click beside the map opens nothing", async () => {
  await open();
  chart.click({ x: 0.5, y: 0, z: 383 });
  chart.click({ x: 0, y: 0.5, z: undefined });
  chart.clickBeside({ x: 7.3, y: 0.2 });
  expect(onPixelClick.mock.calls).toEqual([[{ x: 0.5, y: 0 }], [{ x: 0, y: 0.5 }]]);
});
