// @vitest-environment jsdom
/** A method can be run at once: the page gets the features ready, and says which ones they are. */
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return {
    getDataInfo: vi.fn(), getMapResults: vi.fn(), getCapabilities: vi.fn(), getReferenceSpectrum: vi.fn(),
    getPositions: vi.fn(), buildFeatures: vi.fn(), runMethod: vi.fn(), getJob: vi.fn(), getResult: vi.fn(),
    getFigure: vi.fn(), getCorrelation: vi.fn(),
  };
});
vi.mock("@/api/mva", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/api/map", () => server);
vi.mock("@/components/charts/PlotlyChart", async () => (await import("@/components/mva/testing")).recordedCharts);
vi.mock("@/components/ui/select", async () => (await import("@/components/mva/testing")).nativeSelect);

import { MultivariatePage } from "./MultivariatePage";
import { button, choose, press, renderMap, results, type } from "@/components/map/testing";
import { OUTDATED } from "@/components/mva/Result";
import { INITIAL_MVA } from "@/components/mva/state";
import { chartsOf, dataInfo, draw, features, figures, pcaResult, refusal, resultChart } from "@/components/mva/testing";
import { analysisFrom, analysisState, useAppStore } from "@/store/appStore";

const open = async () => {
  const client = renderMap(<MultivariatePage />);
  await screen.findByRole("tab", { name: "Components" });
  await waitFor(() => expect(button("Run PCA").disabled).toBe(false));
  return client;
};
const tab = (name: string) => fireEvent.mouseDown(screen.getByRole("tab", { name }));
/** What the page asked the server to build when PCA was run. */
const run = async (times = 1) => {
  press("Run PCA");
  await waitFor(() => expect(server.runMethod).toHaveBeenCalledTimes(times));
  return server.buildFeatures.mock.lastCall![0];
};
const BUILDING = "Building the features…";
/** The line about the features, without its button. */
const summary = () => screen.getByText(/^Compared by/).parentElement!.textContent;

beforeEach(() => {
  Object.values(server).forEach((request) => request.mockReset());
  server.getDataInfo.mockResolvedValue(dataInfo);
  server.getMapResults.mockResolvedValue(results);
  server.getCapabilities.mockResolvedValue({ umap: true, pymcr: true, hdbscan: true });
  server.getReferenceSpectrum.mockResolvedValue({ shifts: [300.04, 400, 500.06], intensities: [1, 2, 1] });
  server.getPositions.mockResolvedValue({ x: null, y: null });
  server.buildFeatures.mockResolvedValue(features);
  server.runMethod.mockImplementation(async () => ({ job_id: `pca-${server.runMethod.mock.calls.length}` }));
  server.getJob.mockResolvedValue({ status: "completed", message: "", error: null });
  server.getResult.mockResolvedValue(pcaResult);
  server.getFigure.mockResolvedValue(figures.scores_scatter);
  useAppStore.setState({ mva: INITIAL_MVA });
});
afterEach(cleanup);

describe("before anything can be computed", () => {
  it.each([
    [{ loaded: false }, "Load a dataset first"],
    [{ data_mode: "single" as const }, "Single spectrum loaded"],
  ])("%o: the page says what is missing", async (info, text) => {
    server.getDataInfo.mockResolvedValue({ ...dataInfo, ...info });
    renderMap(<MultivariatePage />);
    expect(await screen.findByText(text)).toBeTruthy();
    expect(screen.queryByRole("tab")).toBeNull();
  });

  it("the background and the crop are recommended, not required", async () => {
    server.getDataInfo.mockResolvedValue({ ...dataInfo, background_subtracted: false, has_crop: false });
    await open();
    const links = screen.getAllByRole("link").map((link) => link.getAttribute("href"));
    expect(links).toEqual(["/background", "/crop"]);
    // Bands chosen by hand leave out the rest of the spectrum; the fitted peaks are nothing but peaks.
    press("Change");
    press(/^Bands/);
    press("Keypoints");
    expect(screen.getByText(/^Recommended first/).textContent).toMatch(/^Recommended first: subtract the background\. /);
    press(/^Peak parameters/);
    expect(screen.queryByText(/^Recommended first/)).toBeNull();
    press(/^Full spectra/);
    await run();
    cleanup();
    server.getDataInfo.mockResolvedValue(dataInfo);
    await open();
    expect(screen.queryByText(/^Recommended first/)).toBeNull();
  });
});

describe("the features", () => {
  it("are built by the first run, and the page says what is in them", async () => {
    server.buildFeatures.mockResolvedValue({
      ...features, n_rows: 8, n_left_out: 3, notes: ["The spectra have 2 different axes."],
      left_out: [{ reason: "the spectrum is flat", count: 2 }, { reason: "the background failed", count: 1 }],
    });
    await open();
    expect(summary()).toBe("Compared by full spectra · Autoscale");
    expect(await run()).toEqual({ mode: "full_spectra" });
    expect(server.runMethod.mock.lastCall![1]).toMatchObject({ feature_matrix_id: "features-1" });
    for (const name of ["Clusters", "Correlation", "Classes"]) {
      tab(name);
      expect(summary()).toBe("Compared by full spectra · Autoscale · 8 spectra × 200 features");
      expect(screen.getByText(
        "3 of 11 spectra are left out: the spectrum is flat (2), the background failed (1).")).toBeTruthy();
      expect(screen.getByText("The spectra have 2 different axes.")).toBeTruthy();
    }
  });

  it("are chosen in the box above, and are others from then on", async () => {
    await open();
    await run();
    expect(await screen.findByText("Result")).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Bands/ })).toBeNull();
    press("Change");
    press(/^Bands/);
    type("Start (cm⁻¹)", "320,5");
    type("Stop (cm⁻¹)", "480");
    type("Size of a band (cm⁻¹)", "20");
    choose("Value of a band", "integral");
    choose("Scaling of every feature", "pareto");
    choose("Normalisation of every spectrum", "vector");
    press("Done");
    // What the others were like is not said of these.
    expect(summary()).toBe("Compared by bands · Vector norm, then Pareto");
    expect(screen.getByText(OUTDATED)).toBeTruthy();

    server.buildFeatures.mockResolvedValue({ ...features, feature_matrix_id: "features-2", n_cols: 8 });
    expect(await run(2)).toEqual({ mode: "bands", bands: {
      submode: "uniform", aggregator: "integral", uniform_start: 320.5, uniform_stop: 480, uniform_size: 20,
    } });
    expect(server.runMethod.mock.lastCall![1]).toMatchObject({
      feature_matrix_id: "features-2", preprocessing: { row_norm: "vector", scaling: "pareto" },
    });
    await waitFor(() => expect(screen.queryByText(OUTDATED)).toBeNull());
    expect(summary()).toBe("Compared by bands · Vector norm, then Pareto · 11 spectra × 8 features");
  });

  it("that cannot be built stop the run", async () => {
    server.buildFeatures.mockRejectedValue(new Error("refused"));
    await open();
    press("Run PCA");
    await waitFor(() => expect(server.buildFeatures).toHaveBeenCalled());
    await waitFor(() => expect(button("Run PCA").disabled).toBe(false));
    expect([server.runMethod.mock.calls.length, screen.queryByText(BUILDING)]).toEqual([0, null]);
  });
});

describe("while the features are being built", () => {
  let answer = (_: object) => {};
  beforeEach(() => {
    server.buildFeatures.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; }));
  });

  it("another page can be looked at", async () => {
    const client = await open();
    press("Run PCA");
    await screen.findByText(BUILDING);
    cleanup();
    renderMap(<MultivariatePage />, client);
    expect(await screen.findByText(BUILDING)).toBeTruthy();
    expect(button("Run PCA").disabled).toBe(true);
    await act(async () => answer(features));
    expect(await screen.findByText("Result")).toBeTruthy();
    expect([server.buildFeatures, server.runMethod].map((request) => request.mock.calls.length)).toEqual([1, 1]);
  });

  it("what is changed is for the next run", async () => {
    await open();
    press("Run PCA");
    await screen.findByText(BUILDING);
    type("Number of components", "3");
    press("Change");
    press(/^Bands/);
    await act(async () => answer(features));
    await waitFor(() => expect(server.runMethod).toHaveBeenCalled());
    expect(server.runMethod.mock.lastCall![1]).toMatchObject({ feature_matrix_id: "features-1", n_components: 5 });
    expect(await screen.findByText(OUTDATED)).toBeTruthy();
    expect(summary()).toBe("Compared by bands · Autoscale");
    // The first choices again: they are the ones of the result.
    press(/^Full spectra/);
    type("Number of components", "5");
    expect(screen.queryByText(OUTDATED)).toBeNull();
  });

  it("another method waits for its turn", async () => {
    server.runMethod.mockImplementation(async (path: string) => ({ job_id: path }));
    await open();
    press("Run PCA");
    press(/^NMF/);
    press("Run NMF");
    await screen.findByText(BUILDING);
    expect(server.buildFeatures).toHaveBeenCalledTimes(1);
    await act(async () => answer(features));
    await waitFor(() => expect(server.runMethod.mock.calls.map(([path]) => path)).toEqual(["pca", "decomposition"]));
    const { runs } = useAppStore.getState().mva;
    expect([runs.pca?.id, runs.nmf?.id]).toEqual(["pca", "decomposition"]);
  });
});

describe("bands", () => {
  beforeEach(async () => {
    await open();
    press("Change");
    press(/^Bands/);
  });

  it("of equal size go from one end of the spectra to the other if nothing else is typed", async () => {
    expect((await screen.findByPlaceholderText("300")).getAttribute("aria-label")).toBe("Start (cm⁻¹)");
    expect(screen.getByPlaceholderText("500.1").getAttribute("aria-label")).toBe("Stop (cm⁻¹)");
    expect((await run()).bands).toEqual({
      submode: "uniform", aggregator: "mean", uniform_start: null, uniform_stop: null, uniform_size: 10,
    });
  });

  it("are drawn with two clicks, listed as they are used, and can be removed", async () => {
    press("Custom (draw)");
    await waitFor(() => expect(chartsOf(280)).toHaveLength(1));
    draw(350);                                      // not drawing yet
    press("Draw a band");
    fireEvent.change(screen.getByLabelText("Name of the band"), { target: { value: " E2g " } });
    draw(390.126);
    expect(screen.getByText("It starts at 390.1 cm⁻¹. Click where it stops.")).toBeTruthy();
    draw(380.04);
    expect(screen.getByText("E2g: 380 to 390.1 cm⁻¹")).toBeTruthy();
    draw(450);                                      // one band per press
    press("Draw a band");
    draw(400);
    draw(410);
    expect((await run()).bands).toEqual({
      submode: "custom", aggregator: "mean", custom: [{ min: 380, max: 390.1, name: "E2g" }, { min: 400, max: 410 }],
    });
    expect(chartsOf(280)[0].figure.layout.shapes.map((shape: any) => [shape.x0, shape.x1])).toEqual([[380, 390.1], [400, 410]]);
    press("Remove E2g: 380 to 390.1 cm⁻¹");
    await waitFor(() => expect(button("Run PCA").disabled).toBe(false));
    expect((await run(2)).bands.custom).toEqual([{ min: 400, max: 410 }]);
  });

  it("around keypoints need one click each", async () => {
    press("Keypoints");
    await waitFor(() => expect(chartsOf(280)).toHaveLength(1));
    draw(384.04);
    draw(407.96);
    expect(screen.getByText("384 ± 5 cm⁻¹")).toBeTruthy();
    expect((await run()).bands.keypoints).toEqual([{ shift: 384, tolerance: 5 }, { shift: 408, tolerance: 5 }]);
  });
});

it("the page does not wait for ever for a spectrum that cannot be drawn", async () => {
  server.getReferenceSpectrum.mockRejectedValue(new Error("refused"));
  await open();
  press("Change");
  press(/^Bands/);
  press("Keypoints");
  expect(screen.getByText("Loading chart…")).toBeTruthy();
  await waitFor(() => expect(screen.queryByText("Loading chart…")).toBeNull());
});

describe("peak parameters", () => {
  it("have the names of the peaks on screen and go as the server knows them, with formulas", async () => {
    await open();
    press("Change");
    await waitFor(() => expect(server.getMapResults).toHaveBeenCalled());
    press(/^Peak parameters/);
    const chosen = () => screen.getAllByRole("button", { pressed: true }).map((b) => b.textContent).filter((text) => text!.includes(" · "));
    expect(chosen()).toEqual(["E2g", "Peak 2"].flatMap((peak) => ["position", "height", "FWHM"].map((what) => `${peak} · ${what}`)));
    press("None");
    expect(chosen()).toEqual([]);
    for (const name of ["E2g · FWHM", "E2g · position"]) fireEvent.click((await screen.findAllByRole("button", { name }))[0]);
    fireEvent.click(screen.getByTitle("Insert peak1_amp"));
    fireEvent.change(screen.getByLabelText("Formula"), {
      target: { value: `${screen.getByLabelText<HTMLInputElement>("Formula").value} / 2` },
    });
    fireEvent.change(screen.getByLabelText("Name of the formula"), { target: { value: "half" } });
    press("Add");
    expect(await run()).toEqual({ mode: "peak_params", peak_params: {
      // In the order of the map, not of the clicks.
      parameters: ["peak1_pos", "peak1_fwhm"], labels: { peak1_pos: "E2g · position", peak1_fwhm: "E2g · FWHM" },
      derived: [{ name: "half", expression: "peak1_amp / 2" }],
    } });
    await screen.findByText("Result");
    expect(screen.queryByText(OUTDATED)).toBeNull();
    // The same ones again are the same features.
    const fwhm = () => screen.getAllByRole("button", { name: "E2g · FWHM" })[0];
    fireEvent.click(fwhm());
    expect(screen.getByText(OUTDATED)).toBeTruthy();
    fireEvent.click(fwhm());
    expect(screen.queryByText(OUTDATED)).toBeNull();
    // They have different units.
    expect(screen.getByLabelText("Normalisation of every spectrum").closest("fieldset")!.disabled).toBe(true);
    expect(screen.getByText("Peak parameters have different units: they cannot be normalised together.")).toBeTruthy();
  });

  it.each([
    ["map", "Run it first"], ["collection", /this file is not a map/],
  ] as const)("of a %s without results: the page says where they come from", async (data_mode, text) => {
    server.getDataInfo.mockResolvedValue({ ...dataInfo, data_mode, has_map_results: false });
    await open();
    press("Change");
    press(/^Peak parameters/);
    expect(screen.getByText(text)).toBeTruthy();
  });
});

describe("the results", () => {
  /** Said once for all the results that are gone. */
  const lost = () => screen.queryByText(/^Results that are gone/)?.textContent;
  const LOST = (names: string) => `Results that are gone: ${names}. The spectra or the map changed, or Nitida was closed ` +
    "during a calculation. Run the methods again to see them.";
  /** The program is closed and opened again: the page has what was saved, and the server these results. */
  const restart = (mva_results: string[]) => {
    cleanup();
    server.getDataInfo.mockResolvedValue({ ...dataInfo, mva_results });
    act(() => useAppStore.setState(analysisFrom(JSON.parse(JSON.stringify(analysisState())))));
    server.getJob.mockClear();
  };
  const shown = () => server.getFigure.mock.lastCall?.[0];

  it("are there after a restart, with their settings, without a click", async () => {
    server.buildFeatures.mockResolvedValue({ ...features, n_cols: 3 });
    await open();
    await run();
    await waitFor(() => expect(shown()).toBe("pca-1"));
    restart(["pca-1"]);
    server.getFigure.mockClear();
    await open();
    expect(await screen.findByText("Result")).toBeTruthy();
    await waitFor(() => expect(resultChart().figure).toMatchObject(figures.scores_scatter));
    expect(shown()).toBe("pca-1");
    // Three features allow three components, not the five that nobody chose: nothing has changed.
    expect(screen.getByLabelText<HTMLInputElement>("Number of components").value).toBe("3");
    expect(summary()).toBe("Compared by full spectra · Autoscale · 11 spectra × 3 features");
    expect([screen.queryByText(OUTDATED), lost()]).toEqual([null, undefined]);
    expect(server.runMethod).toHaveBeenCalledTimes(1);
  });

  it("are there when the calculation ended while the program was being closed", async () => {
    server.getJob.mockResolvedValue({ status: "running", message: "Computing", error: null });
    await open();
    await run();
    await screen.findByText("Computing");
    server.getJob.mockResolvedValue({ status: "completed", message: "", error: null });
    restart(["pca-1"]);
    await open();
    expect(await screen.findByText("Result")).toBeTruthy();
  });

  it("of a calculation that did not end before the program was closed: this is said, not asked for", async () => {
    server.getJob.mockResolvedValue({ status: "running", message: "Computing", error: null });
    await open();
    await run();
    await screen.findByText("Computing");
    for (let restarts = 0; restarts < 2; restarts++) {
      restart([]);
      server.getJob.mockRejectedValue(refusal(404, "This calculation is not running any more. Run the method again."));
      await open();
      expect(lost()).toBe(LOST("PCA"));
      expect([server.getJob.mock.calls.length, screen.queryByRole("alert")]).toEqual([0, null]);
    }
    server.getJob.mockResolvedValue({ status: "completed", message: "", error: null });
    await run(2);
    expect(await screen.findByText("Result")).toBeTruthy();
    expect(lost()).toBeUndefined();
  });

  it("of a method that failed: its reason is not told again after a restart", async () => {
    server.getJob.mockResolvedValue({ status: "error", message: "", error: "Use fewer components." });
    await open();
    await run();
    expect(await screen.findByText("Use fewer components.")).toBeTruthy();
    restart([]);
    await open();
    expect([server.getJob.mock.calls.length, screen.queryByRole("alert"), lost()]).toEqual([0, null, undefined]);
    // The next one is a calculation like any other.
    await run(2);
    await screen.findByText("Use fewer components.");
    server.getJob.mockResolvedValue({ status: "running", message: "Computing", error: null });
    await run(3);
    await screen.findByText("Computing");
    restart([]);
    await open();
    expect(lost()).toBe(LOST("PCA"));
  });

  it("are gone after a change of the spectra: one sentence, until a method is run again", async () => {
    const client = await open();
    await run();
    await screen.findByText("Result");
    server.getDataInfo.mockResolvedValue({ ...dataInfo, mva_version: 4, mva_results: [] });
    await act(() => client.invalidateQueries({ queryKey: ["data", "info"] }));
    await waitFor(() => expect(lost()).toBe(LOST("PCA")));
    expect(screen.queryByText("Result")).toBeNull();
    expect(summary()).toBe("Compared by full spectra · Autoscale");
    await run(2);
    expect(await screen.findByText("Result")).toBeTruthy();
    expect(lost()).toBeUndefined();
  });

  it("of the spectra stay after a new map, the ones of the peak parameters do not", async () => {
    server.getResult.mockImplementation(async (id: string) =>
      (id === "pca-1" ? pcaResult : { views: [], facts: [], notes: ["With the heights."] }));
    server.getCorrelation.mockResolvedValue({
      feature_names: ["1"], target_names: ["2"], feature_axis: null, correlation: [[1]], p_values: [[0]], q_values: null, n: [12],
    });
    const client = await open();
    await run();
    await screen.findByText("Result");
    tab("Correlation");
    fireEvent.click((await screen.findAllByRole("button", { name: "E2g · height" }))[0]);
    await waitFor(() => expect(button("Compute the correlation").disabled).toBe(false));
    press("Compute the correlation");
    expect(await screen.findByText("With the heights.")).toBeTruthy();

    server.getDataInfo.mockResolvedValue({ ...dataInfo, mva_version: 4, mva_results: ["pca-1"] });
    await act(() => client.invalidateQueries({ queryKey: ["data", "info"] }));
    await waitFor(() => expect(lost()).toBe(LOST("correlation")));
    expect(screen.queryByText("With the heights.")).toBeNull();
    // The page stays as the user left it.
    expect(screen.getByRole("tab", { name: "Correlation" }).getAttribute("aria-selected")).toBe("true");
    tab("Components");
    expect(await screen.findByText("Result")).toBeTruthy();
    expect(screen.queryByText(OUTDATED)).toBeNull();
    expect(summary()).toBe("Compared by full spectra · Autoscale · 11 spectra × 200 features");
  });
});
