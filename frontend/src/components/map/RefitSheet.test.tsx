// @vitest-environment jsdom
/** One pixel fitted again by hand: with the model of the map, from the start the user sees. */
import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return {
    getDataInfo: vi.fn(), getMapResults: vi.fn(), getMapStatus: vi.fn(), getPointParams: vi.fn(),
    refitPoint: vi.fn(), revertPoint: vi.fn(), getFittedSpectrumPlot: vi.fn(),
  };
});
vi.mock("@/api/map", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/api/visualization", () => server);
vi.mock("@/components/charts/PlotlyChart", async () => (await import("./testing")).recordedChart);

import { RefitSheet } from "./RefitSheet";
import {
  button, chart, dataInfo, failedPixel, fittedPixel, press, renderMap, results, run, spec, type,
} from "./testing";
import type { MapPointParams, MapRunInfo } from "@/types/api";

const onClose = vi.fn();
const open = async (pixel: MapPointParams, info: MapRunInfo = run) => {
  server.getPointParams.mockResolvedValue(pixel);
  server.getMapResults.mockResolvedValue({ ...results, info });
  const client = renderMap(<RefitSheet point={{ x: pixel.x, y: pixel.y }} onClose={onClose} />);
  await screen.findByText("Start FWHM");
  return client;
};
const rows = () => screen.getAllByRole("row").slice(1).map((row) =>
  within(row).getAllByRole("cell").slice(0, 4).map((cell) => cell.textContent));
const field = (label: string) => screen.getByLabelText<HTMLInputElement>(label).value;
const model = { num_peaks: 2, method: "lmfit", peak_shape: "lorentzian" };
const rigid = { use_rigid_constraints: true, rigid_constraints: spec.rigid_constraints };

beforeEach(() => {
  Object.values(server).forEach((request) => request.mockReset());
  onClose.mockReset();
  server.getDataInfo.mockResolvedValue(dataInfo);
  server.getMapStatus.mockResolvedValue({ job_id: "job-1", status: "completed", progress: 1, message: null });
  server.getFittedSpectrumPlot.mockResolvedValue({
    data: [
      { name: "Spectrum", meta: { role: "data" } }, { name: "Fit", meta: { role: "fit" } },
      { name: "Peak 1", meta: { role: "peak", peak: 1 }, line: { dash: "dot" } },
      { name: "Peak 2", meta: { role: "peak", peak: 2 }, line: { dash: "dot" } },
    ],
    layout: {},
  });
  server.refitPoint.mockResolvedValue({ success: true, warnings: [], map_results_version: 3 });
  server.revertPoint.mockResolvedValue({ success: true, message: "", map_results_version: 4 });
});
afterEach(cleanup);

describe("a fitted pixel", () => {
  it("shows its spectrum and its peaks by name", async () => {
    await open(fittedPixel);
    expect(screen.getByRole("heading").textContent).toBe("Pixel x 0.5, y 0.5");
    expect(screen.getByText("R² 0.9993")).toBeTruthy();
    expect(rows()).toEqual([["E2g", "383.01", "6.02", "838.41"], ["Peak 2", "407.98", "7.04", "963.19"]]);
    await waitFor(() => expect(chart.figure).toBeTruthy());
    expect(chart.figure.data.map((trace: any) => trace.name)).toEqual(["Spectrum", "Fit", "E2g", "Peak 2"]);
    expect(chart.figure.data[2].line).toMatchObject({ dash: "dot", color: "#0072b2" });
    fireEvent.click(screen.getByRole("tab", { name: "Original" }));
    await waitFor(() => expect(server.getFittedSpectrumPlot).toHaveBeenLastCalledWith(
      { x: 0.5, y: 0.5, num_peaks: 2, mode: "original" }));
  });

  it("marks the values that stopped at a limit: they are not measured", async () => {
    const [first, second] = fittedPixel.peaks;
    await open({ ...fittedPixel, peaks: [{ ...first, position: 393, at_limit: ["position"] }, { ...second, fwhm: 14, at_limit: ["fwhm", "amplitude"] }] });
    expect(rows()).toEqual([["E2g", "393at limit", "6.02", "838.41"], ["Peak 2", "407.98", "14at limit", "963.19at limit"]]);
  });

  it("tells what is wrong with the fit of the map, until it is fitted again", async () => {
    await open({ ...fittedPixel, warnings: ["The baseline went down to its limit."] });
    expect(screen.getByText("The baseline went down to its limit.")).toBeTruthy();
    server.refitPoint.mockResolvedValue({ success: true, warnings: ["Peak 1 (383.0 cm⁻¹) is not above the noise."], map_results_version: 3 });
    press("Refit this pixel");
    expect(await screen.findByText("E2g (383.0 cm⁻¹) is not above the noise.")).toBeTruthy();
    expect(screen.queryByText("The baseline went down to its limit.")).toBeNull();
  });

  it("is fitted again inside the limits of the map, and everything drawn from the map follows", async () => {
    const client = await open(fittedPixel);
    client.setQueryData(["viz", "heatmap-plot", "old"], { data: [], layout: {} });
    client.setQueryData(["viz", "surface-plot", "old"], { data: [], layout: {} });
    type("Start position of E2g", "380,5");
    // The next answers are the ones after the refit.
    server.getPointParams.mockResolvedValue({
      ...fittedPixel, refitted: true, r_squared: 0.99999, original: { r_squared: 0.99934, refit_count: 1 },
      peaks: [{ ...fittedPixel.peaks[0], position: 381.2 }, fittedPixel.peaks[1]],
    });
    server.getMapResults.mockResolvedValue({ ...results, refitted_pixels: 1, map_results_version: 3 });
    server.refitPoint.mockResolvedValue({
      success: true, warnings: ["Peak 1 is not above the noise."], map_results_version: 3,
    });
    press("Refit this pixel");
    // A start height is not sent: it has no influence.
    await waitFor(() => expect(server.refitPoint).toHaveBeenCalledWith({
      x: 0.5, y: 0.5, ...model, ...rigid,
      peaks: [{ position: 380.5, width: 6.02 }, { position: 407.98, width: 7.04 }],
    }));
    expect(await screen.findByText("R² 0.9993 in the map → R² 1.0000 refitted by hand")).toBeTruthy();
    // The server only knows numbers.
    expect(screen.getByText("E2g is not above the noise.")).toBeTruthy();
    expect(rows()[0]).toEqual(["E2g", "381.2", "6.02", "838.41"]);
    expect(client.getQueryData(["map", "results"])).toMatchObject({ refitted_pixels: 1, map_results_version: 3 });
    expect(client.getQueryData(["viz", "heatmap-plot", "old"])).toBeUndefined();
    expect(client.getQueryData(["viz", "surface-plot", "old"])).toBeUndefined();
    // Asked for again, the job would make its progress flicker.
    expect(server.getMapStatus).toHaveBeenCalledTimes(1);
  });

  it("gets back what the map had found", async () => {
    await open({ ...fittedPixel, refitted: true, original: { r_squared: 0.5, refit_count: 1 } });
    type("Start FWHM of Peak 2", "11");
    server.getPointParams.mockResolvedValue(fittedPixel);
    press("Restore the value of the map");
    await waitFor(() => expect(server.revertPoint).toHaveBeenCalledWith(0.5, 0.5));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Restore the value of the map" })).toBeNull());
    expect(field("Start FWHM of Peak 2")).toBe("7.04");
  });

  it("marks a start outside the limits of the map", async () => {
    await open(fittedPixel);
    type("Start position of Peak 2", "430");
    expect(screen.getByText("outside 398 to 418")).toBeTruthy();
    // Without the limits there is nothing to be outside of.
    fireEvent.click(screen.getByLabelText("Ignore the limits for this pixel"));
    expect(screen.queryByText(/outside/)).toBeNull();
  });

  describe("that was refitted without the limits of the map", () => {
    const refitted = (position: number): MapPointParams => ({
      ...fittedPixel, refitted: true, without_limits: true, original: { r_squared: 0.5, refit_count: 1 },
      peaks: [fittedPixel.peaks[0], { ...fittedPixel.peaks[1], position }],
    });
    const ignored = () => screen.getByLabelText("Ignore the limits for this pixel").getAttribute("aria-checked") === "true";

    it("starts without them again, until the user wants them back", async () => {
      await open(refitted(425));
      expect(screen.queryByText(/outside/)).toBeNull();
      expect(screen.getByText("The limits are automatic, around the start values.")).toBeTruthy();
      fireEvent.click(screen.getByLabelText("Ignore the limits for this pixel"));
      expect(screen.getByText("outside 398 to 418")).toBeTruthy();
    });

    it("goes on without them also when its values lie inside", async () => {
      await open(refitted(425));
      server.getPointParams.mockResolvedValue(refitted(417.2));
      press("Refit this pixel");
      await waitFor(() => expect(field("Start position of Peak 2")).toBe("417.2"));
      expect(ignored()).toBe(true);
      press("Refit this pixel");
      await waitFor(() => expect(server.refitPoint).toHaveBeenLastCalledWith({
        x: 0.5, y: 0.5, ...model, max_shift: null,
        peaks: [{ position: 383.01, width: 6.02 }, { position: 417.2, width: 7.04 }],
      }));
    });

    it("has them again with the values of the map", async () => {
      await open(fittedPixel);
      fireEvent.click(screen.getByLabelText("Ignore the limits for this pixel"));
      server.getPointParams.mockResolvedValue(refitted(425));
      press("Refit this pixel");
      await screen.findByText("Restore the value of the map");
      expect(ignored()).toBe(true);
      server.getPointParams.mockResolvedValue(fittedPixel);
      press("Restore the value of the map");
      await waitFor(() => expect(screen.queryByText("Restore the value of the map")).toBeNull());
      expect(ignored()).toBe(false);
    });
  });

  it("does not call a value outside of the limit where it stopped", async () => {
    const position: [number, number] = [383.0049, 393];
    await open(
      { ...fittedPixel, peaks: [{ ...fittedPixel.peaks[0], position: 383.0049 }, fittedPixel.peaks[1]] },
      { ...run, spec: { ...spec, rigid_constraints: { ...spec.rigid_constraints, "0": { position } } } },
    );
    expect(field("Start position of E2g")).toBe("383");
    expect(screen.getByText("383 to 393")).toBeTruthy();
  });

  it("shows heights of any size", async () => {
    const heights = [0.000838408, 1234.5678];
    await open({ ...fittedPixel, peaks: fittedPixel.peaks.map((peak, i) => ({ ...peak, amplitude: heights[i] })) });
    expect(rows().map((row) => row[3])).toEqual(["0.000838", "1234.57"]);
  });

  it("says when it is not the place that was clicked: nothing was measured there", async () => {
    server.getMapResults.mockResolvedValue(results);
    server.getPointParams.mockResolvedValue(fittedPixel);
    // Between two cells of a smoothed map: this is the pixel that was clicked.
    renderMap(<RefitSheet point={{ x: 0.7, y: 0.4 }} onClose={onClose} />);
    await screen.findByText("Start FWHM");
    expect(screen.queryByText(/Nothing was measured/)).toBeNull();
    cleanup();
    renderMap(<RefitSheet point={{ x: 0.5, y: 1 }} onClose={onClose} />);
    expect(await screen.findByText("Nothing was measured at x 0.5, y 1. This is the pixel nearest to it.")).toBeTruthy();
  });

  it("keeps the free movement of a map without rigid limits", async () => {
    await open(fittedPixel, { ...run, spec: { ...spec, use_rigid_constraints: false, rigid_constraints: {}, max_shift: 4 } });
    expect(screen.getByText(/each peak may move ± 4 cm⁻¹ from its start position/)).toBeTruthy();
    press("Refit this pixel");
    await waitFor(() => expect(server.refitPoint).toHaveBeenCalledWith({
      x: 0.5, y: 0.5, ...model, max_shift: 4,
      peaks: [{ position: 383.01, width: 6.02 }, { position: 407.98, width: 7.04 }],
    }));
  });
});

describe("a pixel without a fit", () => {
  it("says why and starts from the peaks of the reference pixel, without the limits if they are in the way", async () => {
    await open(failedPixel);
    expect(screen.getByText("no fit")).toBeTruthy();
    expect(screen.getByText("No fit for this pixel: the spectrum is flat")).toBeTruthy();
    expect(screen.getByText(/the peaks of the reference pixel \(x 1, y 0.5\)/)).toBeTruthy();
    expect(rows()).toEqual([["E2g", "—", "—", "—"], ["Peak 2", "—", "—", "—"]]);
    expect(field("Start position of E2g")).toBe("383.01");
    expect(screen.queryByRole("button", { name: "Restore the value of the map" })).toBeNull();
    fireEvent.click(screen.getByLabelText("Ignore the limits for this pixel"));
    expect(screen.getByText("The limits are automatic, around the start values.")).toBeTruthy();
    press("Refit this pixel");
    await waitFor(() => expect(server.refitPoint).toHaveBeenCalledWith({
      x: 1.5, y: 1, ...model, max_shift: null,
      peaks: [{ position: 383.01, width: 5.96 }, { position: 407.99, width: 7.01 }],
    }));
  });
});

it("a pixel is not changed under a running map, which would replace it", async () => {
  server.getMapStatus.mockResolvedValue({ job_id: "job-2", status: "running", progress: 0.2, message: null });
  await open({ ...fittedPixel, refitted: true, original: { r_squared: 0.5, refit_count: 1 } });
  expect(await screen.findByText(/A map is running and will replace this pixel/)).toBeTruthy();
  expect(button("Refit this pixel").disabled).toBe(true);
  expect(button("Restore the value of the map").disabled).toBe(true);
  press("Close");
  expect(onClose).toHaveBeenCalledTimes(1);
});
