// @vitest-environment jsdom
/** Which quantity goes along with which feature: the same in the figure, in the table and in the request. */
import { act, cleanup, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return {
    getDataInfo: vi.fn(), getMapResults: vi.fn(), buildFeatures: vi.fn(), runMethod: vi.fn(), getJob: vi.fn(), stopJob: vi.fn(),
    getResult: vi.fn(), getCorrelation: vi.fn(),
  };
});
vi.mock("@/api/mva", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/api/map", () => server);
vi.mock("@/components/charts/PlotlyChart", async () => (await import("./testing")).recordedCharts);
vi.mock("@/components/ui/select", async () => (await import("./testing")).nativeSelect);

import type { MvaCorrelation } from "@/api/mva";
import { button, choose, press, renderMap, results } from "@/components/map/testing";
import { useAppStore } from "@/store/appStore";
import { CorrelationPanel } from "./CorrelationPanel";
import { strongest } from "./Correlations";
import { OUTDATED } from "./Result";
import { INITIAL_MVA } from "./state";
import { chartsOf, dataInfo, features } from "./testing";

/** Two points of the spectra against two parameters; one of them has the same value everywhere. */
const correlation: MvaCorrelation = {
  feature_names: ["384 cm⁻¹", "440 cm⁻¹"], target_names: ["E2g · height", "flat"], feature_axis: [384, 440],
  correlation: [[0.95, null], [-0.4, null]], p_values: [[0, null], [0.2, null]], q_values: null, n: [11, 9],
};
const table = () => screen.getAllByRole("row").slice(1).map((row) => within(row).getAllByRole("cell").map((c) => c.textContent));
const COMPUTE = "Compute the correlation";
const compute = async (times = 1) => {
  await waitFor(() => expect(button(COMPUTE).disabled).toBe(false));
  press(COMPUTE);
  await waitFor(() => expect(server.runMethod).toHaveBeenCalledTimes(times));
  return server.runMethod.mock.lastCall![1];
};
const coloured = () => chartsOf(480)[0].figure;

beforeEach(() => {
  Object.values(server).forEach((request) => request.mockReset());
  server.getDataInfo.mockResolvedValue(dataInfo);
  server.getMapResults.mockResolvedValue(results);
  server.buildFeatures.mockResolvedValue(features);
  server.runMethod.mockImplementation(async () => ({ job_id: `correlation-${server.runMethod.mock.calls.length}` }));
  server.getJob.mockResolvedValue({ status: "completed", message: "", error: null });
  server.getResult.mockResolvedValue({
    views: [], facts: [{ label: "Method", value: "Pearson" }], notes: ["Neighbouring pixels are often alike."],
  });
  server.getCorrelation.mockResolvedValue(correlation);
  useAppStore.setState({ mva: INITIAL_MVA });
});
afterEach(cleanup);

it("asks for the chosen parameters by their names on screen, and shows the answer", async () => {
  renderMap(<CorrelationPanel />);
  // The first of the two buttons chooses the parameter, the second one is for formulas.
  (await screen.findAllByRole("button", { name: "E2g · height" }))[0].click();
  choose("Method", "spearman");
  choose("Correction for many tests", "bh");
  expect(await compute()).toEqual({
    feature_matrix_id: "features-1", preprocessing: { row_norm: "none" }, method: "spearman", fdr_correction: "bh",
    targets: [{ name: "E2g · height", value: "peak1_amp" }],
  });
  expect(server.runMethod.mock.lastCall![0]).toBe("correlation");
  expect(await screen.findByText("Neighbouring pixels are often alike.")).toBeTruthy();
  expect(screen.getByText("Pearson").previousSibling!.textContent).toBe("Method: ");
  await waitFor(() => expect(table()).toEqual([
    ["384 cm⁻¹", "E2g · height", "0.950", "< 1e-300", "11"], ["440 cm⁻¹", "E2g · height", "-0.400", "2.0e-1", "11"],
  ]));
  expect(server.getCorrelation.mock.calls).toEqual([["correlation-1"]]);
});

it("many features take a while: it says how far it is, and can be stopped", async () => {
  server.getJob.mockResolvedValue({ status: "running", message: "Feature 30 of 900", error: null });
  server.stopJob.mockImplementation(async () => {
    server.getJob.mockResolvedValue({ status: "cancelled", message: "", error: null });
    return { stopped: true };
  });
  renderMap(<CorrelationPanel />);
  await compute();
  expect(await screen.findByText("Feature 30 of 900")).toBeTruthy();
  press("Stop");
  await waitFor(() => expect(button(COMPUTE).disabled).toBe(false));
  expect(server.stopJob).toHaveBeenCalledWith("correlation-1");
  expect([screen.queryByText("Result"), screen.queryByRole("button", { name: "Stop" })]).toEqual([null, null]);
});

it("along the spectra every quantity is a line: 1 where both go up together", async () => {
  renderMap(<CorrelationPanel />);
  await compute();
  await waitFor(() => expect(chartsOf(380)).toHaveLength(1));
  const { data, layout } = chartsOf(380)[0].figure;
  expect(data).toMatchObject([
    { name: "E2g · height", mode: "lines", x: [384, 440], y: [0.95, -0.4] }, { name: "flat", x: [384, 440], y: [null, null] },
  ]);
  expect([layout.xaxis.title.text, layout.yaxis.title.text, layout.yaxis.range]).toEqual(["Raman shift (cm⁻¹)", "r", [-1.05, 1.05]]);
  expect(screen.getByText(/^Near 1: both go up together/)).toBeTruthy();
});

it("many quantities are the rows of coloured cells: red where both go up together", async () => {
  const names = ["a", "b", "c", "d", "e", "f", "g"];
  server.getCorrelation.mockResolvedValue({
    ...correlation, target_names: names, correlation: [names.map(() => 0.95), names.map(() => -0.4)],
    p_values: [names.map(() => 0), names.map(() => 0)], n: names.map(() => 11),
  });
  renderMap(<CorrelationPanel />);
  await compute();
  await waitFor(() => expect(chartsOf(480)).toHaveLength(1));
  const { data: [cells], layout } = coloured();
  expect(cells).toMatchObject({ x: [384, 440], y: names, z: names.map(() => [0.95, -0.4]), zmin: -1, zmax: 1 });
  // The last colour is the one of +1.
  const [r, , b] = cells.colorscale[2][1].match(/\w\w/g).map((part: string) => parseInt(part, 16));
  expect([cells.colorscale[2][0], r > b]).toEqual([1, true]);
  expect(layout.xaxis.title.text).toBe("Raman shift (cm⁻¹)");
  expect(screen.getByText(/^Red: both go up together/)).toBeTruthy();
});

it("features without an axis are listed by name", async () => {
  const bands = { ...correlation, feature_names: ["380–390", "430–450"], feature_axis: null, q_values: [[2e-5, null], [0.2, null]] };
  server.getCorrelation.mockResolvedValue(bands);
  renderMap(<CorrelationPanel />);
  await compute();
  await waitFor(() => expect(chartsOf(480)).toHaveLength(1));
  expect(coloured().data[0]).toMatchObject({ x: bands.target_names, y: bands.feature_names, z: bands.correlation });
  expect(screen.getByRole("columnheader", { name: "q" })).toBeTruthy();
  expect(table()[0]).toEqual(["380–390", "E2g · height", "0.950", "< 1e-300", "2.0e-5", "11"]);
});

it("an answer that was given for other choices says so", async () => {
  renderMap(<CorrelationPanel />);
  await compute();
  await screen.findByText("Result");
  expect(screen.queryByText(OUTDATED)).toBeNull();
  choose("Method", "kendall");
  expect(screen.getByText(OUTDATED)).toBeTruthy();
  await compute(2);
  await waitFor(() => expect(screen.queryByText(OUTDATED)).toBeNull());
});

it.each(["map", "collection"] as const)("works without a fitted map: the features are compared with each other (%s)", async (data_mode) => {
  server.getDataInfo.mockResolvedValue({ ...dataInfo, data_mode, has_map_results: false });
  renderMap(<CorrelationPanel />);
  await screen.findByText(data_mode === "map" ? /^Without a choice, the features are compared/ : /^How closely the features go along with each other/);
  expect(!!screen.queryByText("Compare with")).toBe(data_mode === "map");     // a collection has nothing else to offer
  expect(screen.getByText(/use bands/)).toBeTruthy();
  act(() => useAppStore.getState().setMva({ feature: { mode: "bands" } }));
  expect(screen.queryByText(/use bands/)).toBeNull();
  expect((await compute()).targets).toEqual([]);
});

describe("the strongest correlations", () => {
  const pairs = (result: MvaCorrelation) =>
    strongest(result).map(({ i, j }) => `${result.feature_names[i]} ${result.target_names[j]}`);

  it("of features among themselves: every pair once, none with itself", () => {
    const names = ["a", "b", "c"];
    const r = [[1, 0.2, -0.9], [0.2, 1, 0.5], [-0.9, 0.5, 1]];
    const p = [[null, 0.4, 1e-9], [0.4, null, 0.02], [1e-9, 0.02, null]];
    expect(pairs({ ...correlation, feature_names: names, target_names: names, correlation: r, p_values: p }))
      .toEqual(["a c", "b c", "a b"]);
  });

  it("with targets: not of a feature with the target that is the feature", () => {
    const r = [[1, 0.3], [0.6, -0.7]];
    const p = [[null, 0.1], [1e-4, 1e-6]];
    expect(pairs({ ...correlation, feature_names: ["a", "b"], target_names: ["a", "c"], correlation: r, p_values: p }))
      .toEqual(["b c", "b a", "a c"]);
  });

  it("of quantities that are on both sides: every pair once", () => {
    const [features, targets] = [["a", "b", "c"], ["b", "d", "a"]];
    const r = [[0.9, 0.2, 1], [1, 0.4, 0.9], [0.5, 0.3, 0.6]];
    const p = [[1e-9, 0.5, null], [null, 0.1, 1e-9], [0.01, 0.2, 1e-3]];
    expect(pairs({ ...correlation, feature_names: features, target_names: targets, n: [9, 9, 9], correlation: r, p_values: p }))
      .toEqual(["a b", "c a", "c b", "b d", "c d", "a d"]);
  });

  it("do not begin with a quantity that has a value in three pixels: any three points are nearly a line", () => {
    const r = [[0.999, 0.7], [-0.99, 0.95], [null, 0.96]];
    const p = [[0.03, 1e-60], [0.09, 0], [null, 0]];               // so small that the computer writes 0
    expect(pairs({ ...correlation, feature_names: ["a", "b", "c"], target_names: ["rare", "everywhere"], correlation: r, p_values: p }))
      .toEqual(["c everywhere", "b everywhere", "a everywhere", "a rare", "b rare"]);
  });

  it("begin with those of more spectra where the computer writes 0 for both: 1e-3647 comes before 1e-351", () => {
    expect(pairs({
      ...correlation, feature_names: ["a", "b"], target_names: ["in 700", "in 10000"], n: [700, 10000],
      correlation: [[0.949, 0.902], [-0.95, 1]], p_values: [[0, 0], [0, 0]],
    })).toEqual(["b in 10000", "a in 10000", "b in 700", "a in 700"]);
  });
});
