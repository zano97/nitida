// @vitest-environment jsdom
/** A method from its start to its result: the screen says what is being done, why it failed, and whether
 *  the result on it is the one of the present choices. */
import { cleanup, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return {
    getDataInfo: vi.fn(), getMapResults: vi.fn(), getPositions: vi.fn(), buildFeatures: vi.fn(), runMethod: vi.fn(),
    stopJob: vi.fn(), getJob: vi.fn(), getResult: vi.fn(), getFigure: vi.fn(), getPixel: vi.fn(),
    exportResult: vi.fn(), saveBlob: vi.fn(),
  };
});
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));
vi.mock("sonner", () => ({ toast }));
vi.mock("@/lib/saveFile", () => server);
vi.mock("@/api/mva", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/api/map", () => server);
vi.mock("@/components/charts/PlotlyChart", async () => (await import("./testing")).recordedCharts);
vi.mock("@/components/ui/select", async () => (await import("./testing")).nativeSelect);

import { useQuery } from "@tanstack/react-query";
import { getDataInfo } from "@/api/data";
import type { MvaJob } from "@/api/mva";
import { button, choose, press, renderMap, results, type } from "@/components/map/testing";
import { TURN_AND_ZOOM } from "@/lib/plotlyExport";
import { useAppStore } from "@/store/appStore";
import { OUTDATED } from "./Result";
import { INITIAL_MVA } from "./state";
import {
  chartsOf, click, dataInfo, features, figures, numberAt, pcaResult, pixelResult, positions, refusal, resultChart,
} from "./testing";
import { UnsupervisedPanel } from "./UnsupervisedPanel";

const BEFORE = "This is the result of the run before.";
const GONE = "This calculation is not running any more. Run the method again.";
/** What the server knows of its jobs. */
let jobs: Record<string, MvaJob> = {};
const running = (message = "Computing the components"): MvaJob => ({ status: "running", message, error: null });
const completed: MvaJob = { status: "completed", message: "", error: null };

/** The tab, in a page that knows its data. */
function Tab() {
  useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  return <UnsupervisedPanel capabilities={undefined} />;
}
const open = () => renderMap(<Tab />);
/** Starts PCA, which will have this number and end like this. */
async function run(id: string, end = completed) {
  jobs[id] = end;
  server.runMethod.mockResolvedValueOnce({ job_id: id });
  await waitFor(() => expect(button("Run PCA").disabled).toBe(false));
  press("Run PCA");
  await waitFor(() => expect(server.getJob).toHaveBeenLastCalledWith(id));
}
/** The result whose figure is on screen. */
const shown = () => resultChart()?.figure.of;

beforeEach(() => {
  Object.values(server).forEach((request) => request.mockReset());
  jobs = {};
  server.getDataInfo.mockResolvedValue(dataInfo);
  server.getMapResults.mockResolvedValue(results);
  server.getPositions.mockResolvedValue(positions);
  server.getJob.mockImplementation(async (id: string) => {
    if (!jobs[id]) throw refusal(404, GONE);
    return jobs[id];
  });
  server.getResult.mockResolvedValue(pcaResult);
  server.getFigure.mockImplementation(async (of: string, view: string) => ({ ...figures[view], of }));
  server.getPixel.mockResolvedValue(pixelResult);
  server.buildFeatures.mockResolvedValue(features);
  useAppStore.setState({ mva: INITIAL_MVA });
});
afterEach(cleanup);

describe("a method", () => {
  it("runs with what the page shows, says what it is doing, and then shows what it found", async () => {
    open();
    type("Number of components", "4");
    await run("pca-1", running());
    expect(server.runMethod).toHaveBeenCalledWith("pca", {
      feature_matrix_id: "features-1", preprocessing: { row_norm: "none", scaling: "autoscale" }, n_components: 4,
    });
    expect(await screen.findByText("Computing the components")).toBeTruthy();
    expect(button("Run PCA").disabled).toBe(true);
    expect(screen.queryByText("Result")).toBeNull();

    jobs["pca-1"] = completed;
    expect((await screen.findByText("98.2 % with 5 components")).previousSibling?.textContent).toBe("Explained variance: ");
    expect(button("Run PCA").disabled).toBe(false);
    await waitFor(() => expect(resultChart().figure).toMatchObject(figures.scores_scatter));
    press("Scree");
    await waitFor(() => expect(resultChart().figure).toMatchObject(figures.scree));
    expect(server.getFigure).toHaveBeenLastCalledWith("pca-1", "scree");
    const asked = server.getJob.mock.calls.length;
    await new Promise((resolve) => setTimeout(resolve, 700));
    expect(server.getJob).toHaveBeenCalledTimes(asked);         // it is over: nothing to ask for
  });

  it("that fails says why, once, and leaves the result from before", async () => {
    open();
    await run("pca-1");
    await waitFor(() => expect(shown()).toBe("pca-1"));
    await run("pca-2", { status: "error", message: "", error: "Use fewer components." });
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("Use fewer components."));
    expect(shown()).toBe("pca-1");
    expect(screen.getByText(BEFORE)).toBeTruthy();
    expect(button("Run PCA").disabled).toBe(false);

    await run("pca-3");
    await waitFor(() => expect(shown()).toBe("pca-3"));
    expect([screen.queryByRole("alert"), screen.queryByText(BEFORE)]).toEqual([null, null]);
  });

  it.each([
    ["fails", { status: "error", message: "", error: "Use fewer components." }],
    ["is stopped", { status: "cancelled", message: "", error: null }],
  ] as [string, MvaJob][])("that %s leaves the result from before also for the next visit of the tab", async (_, end) => {
    open();
    await run("pca-1");
    await waitFor(() => expect(shown()).toBe("pca-1"));
    type("Number of components", "4");
    await run("pca-2", end);
    await screen.findByText(BEFORE);
    cleanup();
    open();
    await waitFor(() => expect(shown()).toBe("pca-1"));
    expect(screen.getByText(BEFORE)).toBeTruthy();
    await run("pca-3");
    await waitFor(() => expect(shown()).toBe("pca-3"));
    expect([screen.queryByText(BEFORE), screen.queryByText(OUTDATED)]).toEqual([null, null]);
  });

  it("can be stopped", async () => {
    open();
    await run("pca-1", running());
    server.stopJob.mockImplementation(async (id: string) => {
      jobs[id] = { ...running(), status: "cancelled" };
      return { stopped: true };
    });
    press("Stop");
    await waitFor(() => expect(button("Run PCA").disabled).toBe(false));
    expect(server.stopJob).toHaveBeenCalledWith("pca-1");
    expect([screen.queryByRole("button", { name: "Stop" }), screen.queryByText("Result")]).toEqual([null, null]);
  });

  it("goes on while the page is not on screen", async () => {
    open();
    await run("pca-1", running("Looking for the components"));
    cleanup();
    open();
    expect(await screen.findByText("Looking for the components")).toBeTruthy();
    jobs["pca-1"] = completed;
    await waitFor(() => expect(shown()).toBe("pca-1"));
    cleanup();
    open();
    await waitFor(() => expect(shown()).toBe("pca-1"));
    expect(server.runMethod).toHaveBeenCalledTimes(1);
  });

  it("is waited for when one answer gets lost, but not when the server does not know it any more", async () => {
    open();
    await run("pca-1", running());
    await screen.findByText("Computing the components");
    server.getJob.mockRejectedValueOnce(new Error("Network Error"));
    const asked = server.getJob.mock.calls.length;
    await waitFor(() => expect(server.getJob.mock.calls.length).toBeGreaterThan(asked + 1));
    expect(button("Run PCA").disabled).toBe(true);
    expect(screen.queryByRole("alert")).toBeNull();

    // The program was started again, or the data are others: the page has to learn it.
    server.getDataInfo.mockClear();
    jobs = {};
    expect((await screen.findByRole("alert")).textContent).toBe(GONE);
    expect(button("Run PCA").disabled).toBe(false);
    expect(server.getDataInfo).toHaveBeenCalled();
  });

  it("has a result of its own, with what the user was looking at", async () => {
    open();
    await run("pca-1");
    await screen.findByText("Result");
    press("Loadings");
    await waitFor(() => expect(resultChart().figure).toMatchObject(figures.loadings));
    press(/^NMF/);
    expect(screen.queryByText("Result")).toBeNull();
    press(/^PCA/);
    await run("pca-2");
    await waitFor(() => expect(shown()).toBe("pca-2"));
    press("Loadings");
    await run("pca-3");
    await waitFor(() => expect(shown()).toBe("pca-3"));
    expect(resultChart().figure).toMatchObject(figures.loadings);
  });
});

it("a result says that it was made with other choices, until they are the same again", async () => {
  open();
  await run("pca-1");
  await screen.findByText("Result");
  expect(screen.queryByText(OUTDATED)).toBeNull();
  type("Number of components", "3");
  expect(screen.getByText(OUTDATED)).toBeTruthy();
  type("Number of components", "5");
  expect(screen.queryByText(OUTDATED)).toBeNull();
});

it("a result can be saved with its numbers", async () => {
  const blob = new Blob(["xlsx"]);
  server.exportResult.mockResolvedValue({ blob, filename: "nitida_PCA.xlsx" });
  server.saveBlob.mockResolvedValueOnce("cancelled").mockResolvedValueOnce("saved");
  open();
  await run("pca-1");
  await screen.findByText("Result");
  press("XLSX");
  await waitFor(() => expect(server.saveBlob).toHaveBeenCalledWith(blob, "nitida_PCA.xlsx"));
  await waitFor(() => expect(button("XLSX").disabled).toBe(false));
  expect(toast.success).not.toHaveBeenCalled();
  press("XLSX");
  await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Result saved (XLSX)"));
  expect(server.exportResult.mock.calls).toEqual([["pca-1"], ["pca-1"]]);
});

it("a result that the server does not have any more says so", async () => {
  server.getResult.mockRejectedValue(refusal(404, "This result is no longer available. Run the method again."));
  open();
  await run("pca-1");
  expect((await screen.findByRole("alert")).textContent).toBe("This result is no longer available. Run the method again.");
});

it("the maps of several components are as high as they need to be", async () => {
  server.getFigure.mockResolvedValue({ ...figures.scores_scatter, layout: { height: 614 } });
  open();
  await run("pca-1");
  await waitFor(() => expect(chartsOf(614)).toHaveLength(1));
});

it("a 3D figure says how it is turned and zoomed", async () => {
  server.getFigure.mockResolvedValue({ ...figures.scores_scatter, layout: { scene: {} } });
  open();
  await run("pca-1");
  expect(await screen.findByText(TURN_AND_ZOOM)).toBeTruthy();
});

it("NMF says that it does not use the scaling", () => {
  open();
  press(/^NMF/);
  expect(screen.getByText(/^NMF does not use the scaling of the features/)).toBeTruthy();
  choose("Start", "random");
  expect(useAppStore.getState().mva.options).toEqual({ nmf: { nmf_init: "random" } });
});

describe("a click on a figure shows the spectrum", () => {
  beforeEach(async () => {
    open();
    await run("pca-1");
    await waitFor(() => expect(shown()).toBe("pca-1"));
  });
  const map = async () => {
    press("Score maps");
    await waitFor(() => expect(resultChart().figure).toMatchObject(figures.spatial_score_map));
  };

  it("of a point, by the number that it carries", async () => {
    expect(screen.getByText("Click a point to see its spectrum.")).toBeTruthy();
    expect(screen.queryByText(TURN_AND_ZOOM)).toBeNull();
    click({ x: 1, y: 2, customdata: [7, "x 1.5, y 1"] });
    expect(server.getPixel).toHaveBeenLastCalledWith("pca-1", 7);
    expect(await screen.findByText(`Pixel x ${positions.x[7]}, y ${positions.y[7]} · spectrum #7`)).toBeTruthy();
    expect((await screen.findByText("0.123")).parentElement?.textContent).toBe("PC1: 0.123");
    const [spectrum, place] = chartsOf(240);
    expect(spectrum.figure.data[0]).toMatchObject({ x: pixelResult.shifts, y: pixelResult.intensities });
    expect(place.figure.data[1]).toMatchObject({ x: [positions.x[7]], y: [positions.y[7]] });
    press("Close the spectrum");
    expect(chartsOf(240)).toHaveLength(0);
  });

  it("of a pixel of the map, whatever the order of the file", async () => {
    await map();
    click({ x: 0.5, y: 0, z: 3 });
    expect(server.getPixel).toHaveBeenLastCalledWith("pca-1", numberAt(0.5, 0));
    expect(numberAt(0.5, 0)).toBe(5);
    expect(await screen.findByText("Pixel x 0.5, y 0 · spectrum #5")).toBeTruthy();
  });

  it("but in a hole of the map there is none, and beside the map there is nothing", async () => {
    await map();
    click({ x: 1, y: 0.5 });
    expect(screen.getByText("No spectrum was measured at x 1, y 0.5.")).toBeTruthy();
    click({ x: 0.52, y: 0.1 }, false);
    expect(screen.queryByText(/x 0.52/)).toBeNull();
    expect(server.getPixel).not.toHaveBeenCalled();
    click({ x: 1, y: 0, z: 1 });
    expect(screen.queryByText(/^No spectrum was measured/)).toBeNull();
  });

  it("not where the points are no spectra", async () => {
    press("Loadings");
    await waitFor(() => expect(resultChart().figure).toMatchObject(figures.loadings));
    click({ x: 300, y: 0.1, customdata: 3 });
    expect(server.getPixel).not.toHaveBeenCalled();
    expect(screen.queryByText(/^Click a/)).toBeNull();
  });

  it("with the reason when it has no part in the result", async () => {
    server.getPixel.mockResolvedValue({ ...pixelResult, values: [], left_out: "the spectrum is flat" });
    await map();
    click({ x: 0, y: 1, z: 1 });
    expect(await screen.findByText("This spectrum has no part in the result: the spectrum is flat.")).toBeTruthy();
  });
});

it.each([
  [undefined, "Spectrum #3"], [["1L", "2L", "3L", "bulk"], "Spectrum #3 · bulk"],
])("a spectrum of a collection has a number, a name if the file has names, and no place: %s", async (spectrum_names, called) => {
  server.getPositions.mockResolvedValue({ x: null, y: null });
  server.getDataInfo.mockResolvedValue({ ...dataInfo, spectrum_names });
  open();
  await run("pca-1");
  await waitFor(() => expect(shown()).toBe("pca-1"));
  click({ x: 1, y: 2, customdata: [3, ""] });
  expect(await screen.findByText(called)).toBeTruthy();
  await waitFor(() => expect(chartsOf(240)).toHaveLength(1));
});
