// @vitest-environment jsdom
/** The page from the peak table to the fit: what is on screen, what is sent and what it does to the table. */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return {
    getDataInfo: vi.fn(), getFitResults: vi.fn(), runFit: vi.fn(), detectPeaks: vi.fn(), previewFit: vi.fn(),
    getSystemStatus: vi.fn(), getSpectrumPlot: vi.fn(), getFitPlot: vi.fn(), rememberLastUsed: vi.fn(), compareFits: vi.fn(),
  };
});
const chart = vi.hoisted(() => ({
  figure: undefined as undefined | { data: { name?: string; text?: string[] }[] },
  onCursorClick: undefined as undefined | ((at: { x: number; y: number; reach: number }) => void),
}));
const toast = vi.hoisted(() => ({ success: vi.fn(), info: vi.fn(), error: vi.fn(), dismiss: vi.fn() }));
vi.mock("@/api/data", () => server);
vi.mock("@/api/fitting", () => server);
vi.mock("@/api/system", () => server);
vi.mock("@/api/visualization", () => server);
vi.mock("@/store/presetStore", () => server);
vi.mock("@/components/common/PresetsPanel", () => ({ PresetsPanel: () => null }));
vi.mock("sonner", () => ({ toast }));
vi.mock("@/components/charts/PlotlyChart", () => ({
  PlotlyChart: ({ figure, onCursorClick }: typeof chart) => { Object.assign(chart, { figure, onCursorClick }); return null; },
}));

import { FitPage } from "./FitPage";
import { dataInfo, lastFit, spec } from "@/components/map/testing";
import { buildPeakModel, makePeak } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";

const e2g = makePeak({ position: 383, width: 6, label: "E2g" });
const a1g = makePeak({ position: 408, width: 7 });
/** The table the last fit was made with. */
const table = { peaks: [e2g, a1g], fitMethod: "lmfit", peakShape: "lorentzian", useRigidConstraints: false, maxShift: null } as const;

function open(client = new QueryClient({ defaultOptions: { queries: { retry: false } } })) {
  render(<QueryClientProvider client={client}><MemoryRouter><FitPage /></MemoryRouter></QueryClientProvider>);
  return client;
}
const button = (name: string | RegExp) => screen.findByRole("button", { name });
const shows = async (view: "Start" | "Fit") =>
  waitFor(() => expect(screen.getByRole("tab", { name: view }).getAttribute("aria-selected")).toBe("true"));

beforeEach(() => {
  [...Object.values(server), ...Object.values(toast)].forEach((call) => call.mockReset());
  server.getDataInfo.mockResolvedValue({ ...dataInfo, has_map_results: false });
  server.getSystemStatus.mockResolvedValue({ lmfit_available: true });
  server.getSpectrumPlot.mockResolvedValue({ data: [], layout: {} });
  server.getFitPlot.mockResolvedValue({ data: [], layout: {} });
  server.previewFit.mockImplementation(async ({ peaks }) => ({
    raman_shift: [300, 500], total: [0, 0], components: peaks.map(() => [0, 0]), baseline: 0, background: null,
  }));
  server.rememberLastUsed.mockResolvedValue(undefined);
  useAppStore.setState({ ...table, peaks: [...table.peaks], cropRange: [null, null], lastFit: { ids: [e2g.id, a1g.id], fittedAt: lastFit.fit_context.fitted_at ?? null } });
  server.getFitResults.mockResolvedValue({ ...lastFit, spec: { ...spec, use_rigid_constraints: false } });
});
afterEach(cleanup);

it("opens on the last fit", async () => {
  open();
  await screen.findByText("Fit results");
  await shows("Fit");
});

it("shows the heights and the areas of a normalised spectrum", async () => {
  const peak = { ...lastFit.peaks[0], amplitude: 0.000911701, area: 0.0087, stderr: { amplitude: 0.0000123, position: 0.0123 } };
  server.getFitResults.mockResolvedValue({ ...lastFit, peaks: [peak], spec: { ...spec, num_peaks: 1 } });
  open();
  const cells = [...(await screen.findByText("0.000912")).closest("tr")!.cells].map((cell) => cell.textContent);
  expect(cells.slice(1)).toEqual(["383.01± 0.01", "5.96", "0.000912± 0.0000123", "0.00870"]);
});

it("shows positions and widths to a hundredth of a wavenumber, also those above 1000", async () => {
  const peak = { ...lastFit.peaks[0], position: 2689.614, fwhm: 1034.5, amplitude: 12345.67, area: 2e6, stderr: { position: 0.0512, amplitude: 21.3 } };
  server.getFitResults.mockResolvedValue({ ...lastFit, peaks: [peak], spec: { ...spec, num_peaks: 1 } });
  open();
  const cells = [...(await screen.findByText("2689.61")).closest("tr")!.cells].map((cell) => cell.textContent);
  expect(cells.slice(1)).toEqual(["2689.61± 0.05", "1034.50", "12346± 21.30", "2000000"]);
});

it("compares the engines on the spectrum that is on screen", async () => {
  const result = { r_squared: 0.98765, rmse: 12, time: 0.1 };
  server.compareFits.mockResolvedValue({ lmfit: result, curve_fit: result });
  open();
  for (const change of [{ sampleCoords: [1.5, 0] }, { cropRange: [300, 450] }, { peaks: [e2g] }] as const) {
    fireEvent.click(await button("Compare the two engines"));
    expect(await screen.findAllByText("0.98765")).toHaveLength(2);
    act(() => useAppStore.setState(change as object));
    expect(screen.queryByText("0.98765")).toBeNull();
  }
});

it("opens on the start of the next fit when the table is another one, and stays there or not as the user likes", async () => {
  useAppStore.setState({ peaks: [e2g, makePeak({ position: 420, width: 7 })] });
  open();
  await screen.findByText("Fit results");
  await shows("Start");
  fireEvent.click(screen.getByRole("tab", { name: "Fit" }));
  await shows("Fit");
});

it.each([false, true])("opens on the start of the next fit when the background or the crop changed after the last one (seen before: %s)", async (before) => {
  const fit = { ...lastFit, spec: { ...spec, use_rigid_constraints: false } };
  server.getFitResults.mockResolvedValue({ ...fit, stale: true });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 60_000 } } });
  if (before) {
    client.setQueryData(["data", "info"], { ...dataInfo, has_map_results: false });
    client.setQueryData(["fitting", "results"], { ...fit, stale: false });
    void client.invalidateQueries({ queryKey: ["fitting"] });         // what Apply does on the Background page
  }
  open(client);
  await screen.findByText("Fit results");
  await screen.findByText(/changed after this fit/);
  await shows("Start");
});

it("shows the spectrum that is chosen after a fit, and says of which one the fit is", async () => {
  const collection = { ...dataInfo, data_mode: "collection" as const, has_map_results: false, spectrum_names: ["1L", "2L", "bulk"] };
  const fit = { ...lastFit, spec: { ...spec, use_rigid_constraints: false }, fit_context: { ...lastFit.fit_context, sample_coords: [2, 0] } };
  const choose = async (number: number, stale: boolean) => {
    server.getDataInfo.mockResolvedValue({ ...collection, sample_coords: [number, 0] });
    server.getFitResults.mockResolvedValue({ ...fit, stale });
    await act(() => client.invalidateQueries());
  };
  server.getDataInfo.mockResolvedValue({ ...collection, sample_coords: [2, 0] });
  server.getFitResults.mockResolvedValue({ ...fit, stale: false });
  const client = open();
  await screen.findByText("#2 · bulk");
  await shows("Fit");
  expect(screen.queryByText(/\bmap\b/)).toBeNull();              // these spectra have none
  for (const [number, name] of [[1, "#1 · 2L"], [0, "#0 · 1L"]] as const) {
    await choose(number, true);
    await screen.findByText(name);
    await shows("Start");
    fireEvent.click(screen.getByRole("tab", { name: "Fit" }));    // the old fit is one click away
    await screen.findByText("#2 · bulk");
    await act(() => client.invalidateQueries());                   // and stays, whatever is asked for again
    await shows("Fit");
  }
});

it("stays on the start when a map that ends brings the fit it began with", async () => {
  const fit = { ...lastFit, spec: { ...spec, use_rigid_constraints: false } };
  server.getFitResults.mockResolvedValue(null);
  const client = open();
  await waitFor(() => expect(client.getQueryData(["fitting", "results"])).toBeNull());
  server.getFitResults.mockResolvedValue(fit);
  await act(() => client.invalidateQueries({ queryKey: ["fitting"] }));
  await screen.findByText("Fit results");
  await shows("Start");
});

it("does not leave the fit while the table beside it is edited", async () => {
  open();
  await screen.findByText("Fit results");
  await shows("Fit");
  act(() => useAppStore.getState().updatePeak(a1g.id, { width: 9 }));
  await screen.findByText(/changed after this fit/);
  await shows("Fit");
});

it("sends the table and shows the result", async () => {
  server.getFitResults.mockResolvedValue(null);
  server.runFit.mockResolvedValue({ ...lastFit, spec: { ...spec, use_rigid_constraints: false } });
  open();
  await shows("Start");
  fireEvent.click(await button("Fit 2 peaks"));
  await screen.findByText("Fit results");
  await shows("Fit");
  expect(server.runFit).toHaveBeenCalledWith(buildPeakModel({ ...table, peaks: [e2g, a1g] }));
  expect(server.rememberLastUsed).toHaveBeenCalledTimes(1);
  // The offer to repeat the analysis before would now repeat this one.
  expect(toast.dismiss).toHaveBeenCalledWith("loaded");
});

it("fits an empty table with the peaks it detects", async () => {
  useAppStore.setState({ peaks: [] });
  server.getFitResults.mockResolvedValue(null);
  server.detectPeaks.mockResolvedValue({ peaks: [{ position: 520.7, width: 3.5, height: 900, intensity: 1000 }] });
  server.runFit.mockResolvedValue(lastFit);
  open();
  fireEvent.click(await button("Find the peaks and fit"));
  await waitFor(() => expect(server.runFit).toHaveBeenCalled());
  expect(server.runFit.mock.calls[0][0].peaks).toMatchObject([{ position: 520.7, width: 3.5 }]);
  expect(useAppStore.getState().peaks).toMatchObject([{ position: 520.7, width: 3.5 }]);
});

it("detects again after a fit, over a table made by hand, and gives that back", async () => {
  server.detectPeaks.mockResolvedValue({ peaks: [{ position: 520.7, width: 3.5, height: 900, intensity: 1000 }] });
  open();
  await screen.findByText("Fit results");
  fireEvent.click(await button("Auto-detect"));
  await waitFor(() => expect(useAppStore.getState().peaks).toMatchObject([{ position: 520.7 }]));
  await shows("Start");
  const { action } = toast.success.mock.calls[0][1];
  act(() => action.onClick());
  expect(useAppStore.getState().peaks).toMatchObject([{ position: 383, label: "E2g" }, { position: 408 }]);
});

/** What auto-detect finds: peaks at these places. */
const finds = (...positions: number[]) =>
  server.detectPeaks.mockResolvedValue({ peaks: positions.map((position) => ({ position, width: 4, height: 1, intensity: 1 })) });
const positions = () => useAppStore.getState().peaks.map((peak) => peak.position);
const steps = () => useAppStore.getState().peakHistory.length;
/** Auto-detect over the table [383, 408], which the user had changed before. */
const detectOverTheTable = async () => {
  act(() => useAppStore.setState({ peakHistory: [[e2g]] }));
  open();
  await screen.findByText("Fit results");
  fireEvent.click(await button("Auto-detect"));
  await waitFor(() => expect(positions()).not.toEqual([383, 408]));
};
const said = () => toast.success.mock.lastCall!;
const undoOfTheMessage = () => act(() => said()[1].action.onClick());

it("the message gives back the table it speaks of, whatever was done with the peaks since, in one step", async () => {
  finds(520.7);
  await detectOverTheTable();
  const found = useAppStore.getState().peaks;
  act(() => useAppStore.getState().updatePeak(found[0].id, { position: 521 }));
  act(() => useAppStore.getState().addPeak({ position: 960 }));
  undoOfTheMessage();
  expect(positions()).toEqual([383, 408]);
  act(() => useAppStore.getState().undoPeaks());
  expect(positions()).toEqual([521, 960]);
});

it("the message does nothing when its table is there again already", async () => {
  finds(520.7);
  await detectOverTheTable();
  fireEvent.keyDown(document.body, { key: "z", ctrlKey: true });
  expect(positions()).toEqual([383, 408]);
  const before = steps();
  undoOfTheMessage();
  expect([positions(), steps()]).toEqual([[383, 408], before]);
});

it("after other options the message has the new number, and still gives back the user's table", async () => {
  act(() => useAppStore.setState({ detectCount: 3 }));
  finds(383, 408, 520.7);
  await detectOverTheTable();
  expect(said()[0]).toBe("3 peaks found");
  finds(383, 520.7);
  fireEvent.change(screen.getByLabelText("Number of peaks"), { target: { value: "2" } });
  fireEvent.blur(screen.getByLabelText("Number of peaks"));
  await waitFor(() => expect(positions()).toEqual([383, 520.7]));
  expect(said()).toMatchObject(["2 peaks found", { id: "peaks-detected" }]);
  undoOfTheMessage();
  expect(positions()).toEqual([383, 408]);
  expect(useAppStore.getState().peaks[0].label).toBe("E2g");
  act(() => useAppStore.getState().undoPeaks());
  expect(positions()).toEqual([383, 520.7]);
});

it("no message is left about peaks that took the place of nothing", async () => {
  finds(520.7);
  await detectOverTheTable();
  act(() => useAppStore.getState().setPeaks([]));
  finds(383, 520.7);
  toast.success.mockClear();
  fireEvent.click(await button("Auto-detect"));
  await waitFor(() => expect(positions()).toEqual([383, 520.7]));
  expect(toast.success).not.toHaveBeenCalled();
  expect(toast.dismiss).toHaveBeenLastCalledWith("peaks-detected");
});

it("keeps the peaks found with the newest options when an earlier answer comes later", async () => {
  const answers: ((positions: number[]) => void)[] = [];
  server.detectPeaks.mockImplementation(() => new Promise((resolve) => {
    answers.push((positions) => resolve({ peaks: positions.map((position) => ({ position, width: 4, height: 1, intensity: 1 })) }));
  }));
  useAppStore.setState({ peaks: [], detectCount: 3 });
  open();
  fireEvent.click(await button("Auto-detect"));
  await waitFor(() => expect(answers).toHaveLength(1));
  await act(async () => answers[0]([383]));
  for (const [i, count] of ["2", "1"].entries()) {
    fireEvent.change(screen.getByLabelText("Number of peaks"), { target: { value: count } });
    fireEvent.blur(screen.getByLabelText("Number of peaks"));
    await waitFor(() => expect(answers).toHaveLength(i + 2));
  }
  await act(async () => answers[2]([408]));
  await act(async () => answers[1]([383, 395]));
  expect(useAppStore.getState().peaks.map((peak) => peak.position)).toEqual([408]);
});

it("says why nothing was detected and leaves the table alone", async () => {
  server.detectPeaks.mockResolvedValue({ peaks: [] });
  open();
  await screen.findByText("Fit results");
  fireEvent.click(await button("Auto-detect"));
  await waitFor(() => expect(toast.error).toHaveBeenCalledWith(expect.stringMatching(/^No peak found/), expect.anything()));
  expect(useAppStore.getState().peaks).toHaveLength(2);
});

it("says which peaks the crop leaves outside, and starts a new one inside", async () => {
  useAppStore.setState({ cropRange: [100, 400] });   // the spectrum itself starts at 200
  open();
  expect((await screen.findByText(/outside the part/)).textContent)
    .toBe("Peak 2 is outside the part of the spectrum that is fitted (200–400 cm⁻¹).");
  fireEvent.click(await button("Type one"));
  expect(useAppStore.getState().peaks[2].position).toBe(300);
});

it("draws the curves of the peaks that are inside, each with its number of the table", async () => {
  useAppStore.setState({ peaks: [e2g, a1g, makePeak({ position: 420, width: 7 })], cropRange: [400, 415] });
  open();
  const drawn = () => chart.figure?.data.map(({ name, text }) => text ?? name);
  await waitFor(() => expect(drawn()).toEqual(["Start 2", ["2"]]));
  expect(server.previewFit.mock.calls.map(([{ peaks }]) => peaks.map((p: { position: number }) => p.position))).toEqual([[408]]);
  // The table says which ones are outside: once is enough.
  expect(screen.getAllByText(/outside the part/)).toHaveLength(1);
  fireEvent.click(await button("Leave them out"));
  await waitFor(() => expect(drawn()).toEqual(["Start 1", ["1"]]));
  // Nothing of the table is here: how to begin.
  act(() => useAppStore.setState({ peaks: [e2g, a1g], cropRange: [600, 900] }));
  await screen.findByText(/^Auto-detect the peaks, click them/);
  expect(chart.figure?.data).toEqual([]);
  expect(server.previewFit).toHaveBeenCalledTimes(2);
});

it("starts a clicked peak with the width of the band that is there", async () => {
  server.detectPeaks.mockResolvedValue({ peaks: [{ position: 520.7, width: 3.5, height: 900, intensity: 1000 }] });
  open();
  await screen.findByText("Fit results");
  expect(chart.onCursorClick).toBeUndefined();
  fireEvent.click(await button("Click to add"));
  // A click made before the bands have arrived takes the typical width: until then, click again.
  await waitFor(() => {
    useAppStore.setState({ peaks: [...table.peaks] });
    act(() => chart.onCursorClick!({ x: 521.2, y: 0, reach: 2 }));
    expect(useAppStore.getState().peaks[2]).toMatchObject({ position: 521.2, width: 3.5 });
  });
  expect(server.detectPeaks).toHaveBeenCalledTimes(1);
  act(() => chart.onCursorClick!({ x: 450, y: 0, reach: 2 }));
  // 450: nothing is there, so the typical width of 3.5, 6 and 7.
  expect(useAppStore.getState().peaks[3]).toMatchObject({ position: 450, width: 6 });
});

it("stops adding peaks with Escape, unless that has closed a window", async () => {
  open();
  fireEvent.click(await button("Click to add"));
  document.addEventListener("keydown", (e) => e.preventDefault(), { capture: true, once: true });
  fireEvent.keyDown(document.body, { key: "Escape" });
  await button("Done");
  fireEvent.keyDown(document.body, { key: "Escape" });
  await button("Click to add");
});
