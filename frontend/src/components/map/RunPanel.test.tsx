// @vitest-environment jsdom
/** The map fits exactly what the panel shows, and the panel shows the peak table of the Fit page. */
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  // The store takes its storage when it is imported.
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return {
    startMapAnalysis: vi.fn(), cancelMapAnalysis: vi.fn(), getMapStatus: vi.fn(), getMapResults: vi.fn(),
    getFitResults: vi.fn(), getDataInfo: vi.fn(), rememberLastUsed: vi.fn(),
  };
});
vi.mock("@/api/map", () => server);
vi.mock("@/api/fitting", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/store/presetStore", () => server);

import { RunPanel } from "./RunPanel";
import { button, dataInfo, lastFit, press, renderMap, results, run, spec } from "./testing";
import { makePeak } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";

const e2g = makePeak({ position: 383, width: 6, label: "E2g" });
const a1g = makePeak({ position: 408, width: 7 });
const noMap = { ...dataInfo, has_map_results: false };
const open = (info = dataInfo) => {
  server.getDataInfo.mockResolvedValue(info);
  return renderMap(<RunPanel info={info} />);
};
const sent = async () => {
  await waitFor(() => expect(server.startMapAnalysis).toHaveBeenCalledTimes(1));
  return server.startMapAnalysis.mock.calls[0][0];
};

beforeEach(() => {
  Object.values(server).forEach((request) => request.mockReset());
  server.startMapAnalysis.mockResolvedValue({ job_id: "job-1", message: "" });
  server.getMapStatus.mockResolvedValue({ job_id: null, status: "idle", progress: 0, message: null });
  server.getMapResults.mockResolvedValue(results);
  server.getFitResults.mockResolvedValue(lastFit);
  server.rememberLastUsed.mockResolvedValue(undefined);
  useAppStore.setState({
    peaks: [e2g, a1g], fitMethod: "lmfit", peakShape: "lorentzian", useRigidConstraints: true, maxShift: null,
  });
});
afterEach(cleanup);

describe("what a map fits", () => {
  it("is the ticked rows of the peak table with their limits, as the panel says", async () => {
    const shoulder = makePeak({ position: 395, width: 5, enabled: false });
    const limited = { ...e2g, limits: { ...e2g.limits, position: [380, 386] as [number, number] } };
    useAppStore.setState({ peaks: [limited, shoulder, a1g] });
    open(noMap);
    expect(screen.getByText("2 peaks").nextSibling?.textContent).toBe("383 (E2g), 408 cm⁻¹");
    expect(screen.getByText("Limits").nextSibling?.textContent).toBe("rigid limits");
    expect(screen.getByText("Engine").nextSibling?.textContent).toBe("Enhanced");
    press("Fit all 12 pixels");
    expect(await sent()).toEqual({
      num_peaks: 2, method: "lmfit", peak_shape: "lorentzian",
      peaks: [{ position: 383, width: 6, assignment: "E2g" }, { position: 408, width: 7 }],
      use_rigid_constraints: true,
      rigid_constraints: {
        "0": { position: [380, 386], width: [3, 12] },
        "1": { position: [398, 418], width: [3.5, 14] },
      },
      use_reference_point: true, rows: [limited.id, a1g.id],
    });
  });

  it("names the free movement and the applied processing, and can leave the neighbours out", async () => {
    useAppStore.setState({ useRigidConstraints: false, maxShift: 4, fitMethod: "curve_fit", peakShape: "voigt" });
    open({ ...noMap, background_subtracted: true, has_crop: true });
    const facts = ["Limits", "Engine", "Peak shape", "Background", "Crop"].map(
      (name) => screen.getByText(name).nextSibling?.textContent,
    );
    expect(facts).toEqual([
      "each peak may move ± 4 cm⁻¹", "Standard", "Pseudo-Voigt",
      "subtracted, as on the Background page", "applied, as on the Crop page",
    ]);
    fireEvent.click(screen.getByLabelText("Use the solutions of neighbouring pixels (recommended)"));
    press("Fit all 12 pixels");
    expect(await sent()).toMatchObject({ method: "curve_fit", max_shift: 4, use_reference_point: false });
  });

  it("is the last fit when no peak is ticked: only that is asked for", async () => {
    useAppStore.setState({ peaks: [{ ...e2g, enabled: false }] });
    open(noMap);
    expect(await screen.findByText("383 (E2g), 408 cm⁻¹")).toBeTruthy();
    expect(screen.getByText(/the map repeats the last fit of the Fit page/)).toBeTruthy();
    press("Fit all 12 pixels");
    expect(await sent()).toEqual({ use_reference_point: true });
    await screen.findByText("0%");
    // An empty table is not a set of settings to come back to.
    expect(server.rememberLastUsed).not.toHaveBeenCalled();
  });

  it("is nothing without peaks and without a fit: the page says where to set them", async () => {
    useAppStore.setState({ peaks: [] });
    server.getFitResults.mockResolvedValue(null);
    open(noMap);
    expect(button("Fit all 12 pixels").disabled).toBe(true);
    // Not said before it is known.
    expect(screen.queryByText(/There are no peaks to fit yet/)).toBeNull();
    const link = await screen.findByRole("link", { name: "Set them on the Fit page" });
    expect(link.getAttribute("href")).toBe("/fit");
    expect(button("Fit all 12 pixels").disabled).toBe(true);
  });

  it("is not started with limits that nothing can respect", () => {
    useAppStore.setState({ peaks: [{ ...e2g, limits: { ...e2g.limits, width: [12, 3] } }] });
    open(noMap);
    expect(screen.getByText(/a minimum above the maximum/)).toBeTruthy();
    expect(button("Fit all 12 pixels").disabled).toBe(true);
    // Switched off, the limits are not sent.
    cleanup();
    useAppStore.setState({ useRigidConstraints: false });
    open(noMap);
    expect(button("Fit all 12 pixels").disabled).toBe(false);
  });

  it("is not started with peaks that the crop leaves out: they are named together, and one click leaves them out", () => {
    const silicon = makePeak({ position: 520, width: 5 }), oxide = makePeak({ position: 560, width: 9 });
    useAppStore.setState({ peaks: [e2g, silicon, a1g, oxide], cropRange: [340, 480] });
    open(noMap);
    expect(screen.getByText(/outside the part/).textContent)
      .toBe("Peaks 2, 4 are outside the part of the spectrum that is fitted (340–480 cm⁻¹).");
    expect(button("Fit all 12 pixels").disabled).toBe(true);
    press("Leave them out");
    expect(screen.queryByText(/outside the part/)).toBeNull();
    expect(button("Fit all 12 pixels").disabled).toBe(false);
    expect(useAppStore.getState().peaks.map((p) => p.enabled)).toEqual([true, false, true, false]);
    useAppStore.setState({ cropRange: [null, null] });
  });
});

describe("a running map", () => {
  it("is followed from the start, can be stopped, and its settings are remembered", async () => {
    server.getMapStatus.mockResolvedValueOnce({ job_id: "old", status: "completed", progress: 1, message: null });
    server.getMapStatus.mockResolvedValue({ job_id: "job-1", status: "running", progress: 0.42, message: null });
    server.cancelMapAnalysis.mockResolvedValue({ cancelled: true });
    const client = open();
    await screen.findByText("Fit all 12 pixels");
    await waitFor(() => expect(client.getQueryData(["map", "job"])).toMatchObject({ job_id: "old" }));
    press("Fit all 12 pixels");
    expect(await screen.findByText("0%")).toBeTruthy();
    expect(client.getQueryData(["map", "job"])).toEqual({ job_id: "job-1", status: "running", progress: 0, message: null });
    expect(server.rememberLastUsed).toHaveBeenCalledTimes(1);
    expect(await screen.findByText("42%")).toBeTruthy();
    expect(screen.getByText(/The map below is the one from before/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Fit all/ })).toBeNull();
    press("Cancel");
    expect(await screen.findByText("Stopping…")).toBeTruthy();
    expect(server.cancelMapAnalysis).toHaveBeenCalledTimes(1);
    expect(button("Cancel").disabled).toBe(true);
  });

  it("started from another window is followed too, when this one is refused", async () => {
    open();
    await screen.findByText("Fit all 12 pixels");
    await waitFor(() => expect(server.getMapStatus).toHaveBeenCalledTimes(1));
    server.startMapAnalysis.mockRejectedValue(new Error("Map analysis already running"));
    server.getMapStatus.mockResolvedValue({ job_id: "other", status: "running", progress: 0.3, message: null });
    press("Fit all 12 pixels");
    expect(await screen.findByText("30%")).toBeTruthy();
  });

  it("that failed says why, and the map from before is still there", async () => {
    server.getMapStatus.mockResolvedValue({
      job_id: "job-1", status: "error", progress: 0.1, message: "No pixel of the map could be fitted: the spectrum is flat",
    });
    open();
    expect(await screen.findByText(
      "The last run failed. No pixel of the map could be fitted: the spectrum is flat",
    )).toBeTruthy();
    expect(await screen.findByText("The map below is the one from before.")).toBeTruthy();
    expect(button("Fit all 12 pixels").disabled).toBe(false);
  });
});

describe("what the panel warns about", () => {
  it("is nothing while the table, the last fit and the map agree", async () => {
    const client = open();
    await waitFor(() => {
      expect(client.getQueryData(["fitting", "results"])).toBe(lastFit);
      expect(client.getQueryData(["map", "results"])).toBe(results);
    });
    await act(async () => {});
    expect(screen.queryAllByRole("listitem")).toEqual([]);
  });

  it("is a table changed after the last fit and after the map, and refits that would go", async () => {
    server.getMapResults.mockResolvedValue({ ...results, refitted_pixels: 3 });
    useAppStore.setState({ peaks: [e2g, { ...a1g, width: 9 }] });
    open();
    expect(await screen.findByText(/The peak table changed after the last fit/)).toBeTruthy();
    expect(await screen.findByText(/The map below was made with other peaks or options/)).toBeTruthy();
    expect(screen.getByText("Running again also replaces what you refitted by hand (3 pixels).")).toBeTruthy();
  });

  it("is a background, crop or cosmic ray choice that is newer than the map", async () => {
    server.getMapResults.mockResolvedValue({ ...results, stale: true });
    open();
    expect(await screen.findByText(/The background, the crop or the cosmic ray removal changed after the map/)).toBeTruthy();
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
  });

  it("says in one line why the map is not the one of now, also after a run that failed", async () => {
    server.getMapResults.mockResolvedValue({ ...results, stale: true });
    server.getMapStatus.mockResolvedValue({ job_id: "job-1", status: "error", progress: 0, message: "The spectrum is flat." });
    useAppStore.setState({ peaks: [e2g, { ...a1g, width: 9 }] });
    open();
    await screen.findByText(/^The map below was made with other peaks or options, and with another background/);
    await screen.findByText("The last run failed. The spectrum is flat.");
    await screen.findByText(/The peak table changed after the last fit/);
    expect(screen.getAllByRole("listitem")).toHaveLength(3);
  });

  it("is a map made from another fit than the one it would repeat", async () => {
    useAppStore.setState({ peaks: [] });
    server.getMapResults.mockResolvedValue({ ...results, info: { ...run, spec: { ...spec, method: "curve_fit" } } });
    open();
    expect(await screen.findByText(/The map below was made with other peaks or options/)).toBeTruthy();
  });
});
