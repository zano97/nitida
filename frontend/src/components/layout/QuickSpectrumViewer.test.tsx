// @vitest-environment jsdom
/**
 * What the quick viewer shows must be the spectrum that gets fitted.
 *
 * The server works on the pixel closest to what was typed, or on the centre of the map while
 * nothing is picked. The viewer used to name the typed numbers, and started at (0, 0): "Show"
 * then drew a corner of the map while the Fit page fitted the centre.
 */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { server, api } = vi.hoisted(() => {
  // Newer Node versions define their own, empty, localStorage: jsdom's never shows up.
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {}, removeItem: () => {} });
  // A server with a map of 3 x 2 pixels, 2.5 apart, and its rule for the working pixel.
  const server = {
    info: {} as Record<string, unknown>,
    xs: [] as number[],
    ys: [] as number[],
    picked: null as [number, number] | null,
  };
  const closest = (values: number[], v: number) =>
    values.reduce((best, w) => (Math.abs(w - v) < Math.abs(best - v) ? w : best));
  const pixel = (x: number, y: number) => ({ x: closest(server.xs, x), y: closest(server.ys, y) });
  const centre = () => ({ x: server.xs[server.xs.length >> 1], y: server.ys[server.ys.length >> 1] });
  const spectrum = (at: { x: number; y: number }) => ({ ...at, raman_shift: [100, 200], intensity: [at.x, at.y] });
  return {
    server,
    api: {
      getDataInfo: vi.fn(async () => ({ ...server.info, sample_coords: server.picked })),
      getInitialSpectrum: vi.fn(async () => spectrum(server.picked ? pixel(...server.picked) : centre())),
      getSpectrum: vi.fn(async (x: number, y: number) => spectrum(pixel(x, y))),
      setSample: vi.fn(async (x: number, y: number) => {
        const at = pixel(x, y);
        server.picked = [at.x, at.y];
        return { success: true, message: "", ...at };
      }),
      getSpectrumPlot: vi.fn(async (body: { x: number; y: number }) => ({ data: [pixel(body.x, body.y)], layout: {} })),
    },
  };
});
vi.mock("@/api/data", () => api);
vi.mock("@/api/visualization", () => ({ getSpectrumPlot: api.getSpectrumPlot }));
vi.mock("@/components/charts/PlotlyChart", () => ({
  PlotlyChart: ({ figure }: any) => <output>{JSON.stringify(figure.data[0])}</output>,
}));

import { useAppStore } from "@/store/appStore";
import { QuickSpectrumViewer } from "./QuickSpectrumViewer";

let client: QueryClient;

function open(info: Record<string, unknown> = {}, xs = [0, 2.5, 5], ys = [0, 2.5]) {
  Object.assign(server, { xs, ys, picked: null });
  server.info = { loaded: true, data_mode: "map", ...info };
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <QuickSpectrumViewer />
    </QueryClientProvider>,
  );
}

const field = (label: string) => screen.getByLabelText<HTMLInputElement>(label);
/** The fields take over a new sample a moment after its name is there. */
const expectFields = (...values: string[]) =>
  waitFor(() => expect([field("X").value, field("Y").value]).toEqual(values));
const type = (label: string, text: string) => {
  fireEvent.change(field(label), { target: { value: text } });
  fireEvent.blur(field(label));
};
const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
const plotted = async () => JSON.parse((await screen.findByRole("status")).textContent!);

beforeEach(() => {
  vi.clearAllMocks();
  useAppStore.getState().resetPipeline();
});
afterEach(cleanup);

describe("the quick viewer", () => {
  it("starts at the centre of the map, which is fitted while nothing is picked", async () => {
    open();
    expect(await screen.findByText("Sample: (2.5, 2.5)")).toBeTruthy();
    await expectFields("2.5", "2.5");
    click("Show");
    expect(await plotted()).toEqual({ x: 2.5, y: 2.5 });
    expect(screen.getByRole("heading").textContent).toBe("Spectrum (2.5, 2.5)");
  });

  it("names, stores and shows the pixel that was really taken as sample", async () => {
    open();
    await screen.findByText("Sample: (2.5, 2.5)");
    type("X", "4,1");
    type("Y", "0.7");
    click("Use as sample");
    expect(await screen.findByText("Sample: (5, 0)")).toBeTruthy();
    expect(api.setSample).toHaveBeenCalledWith(4.1, 0.7);
    await expectFields("5", "0");
    expect(useAppStore.getState().sampleCoords).toEqual([5, 0]);
    click("Show");
    expect(await plotted()).toEqual({ x: 5, y: 0 });
  });

  it("does not overwrite what is typed the moment the sample is there", async () => {
    open();
    // waitFor looks again right after every change of the page, before anything else can run.
    await waitFor(() => {
      screen.getByText("Sample: (2.5, 2.5)");
      type("X", "4.1");
    });
    click("Use as sample");
    await waitFor(() => expect(api.setSample).toHaveBeenCalledWith(4.1, 2.5));
  });

  it("shows one pixel under its own name, and then takes that one", async () => {
    open();
    await screen.findByText("Sample: (2.5, 2.5)");
    type("X", "4.1");
    type("Y", "0.7");
    click("Show");
    expect(await plotted()).toEqual({ x: 5, y: 0 });
    expect(api.getSpectrumPlot).toHaveBeenCalledWith({ x: 5, y: 0, show_processed: true });
    expect(screen.getByRole("heading").textContent).toBe("Spectrum (5, 0)");
    // Looking at a spectrum does not pick it.
    expect(screen.getByText("Sample: (2.5, 2.5)")).toBeTruthy();
    click("Use as sample");
    await waitFor(() => expect(api.setSample).toHaveBeenCalledWith(5, 0));
  });

  it("corrects the fields also when the sample stays the same pixel", async () => {
    open();
    await screen.findByText("Sample: (2.5, 2.5)");
    type("X", "4.1");
    click("Use as sample");
    await screen.findByText("Sample: (5, 2.5)");
    type("X", "4.6");
    click("Use as sample");
    await waitFor(() => expect(api.setSample).toHaveBeenCalledTimes(2));
    await expectFields("5", "2.5");
  });

  it("refreshes every page that works on the sample", async () => {
    open();
    await screen.findByText("Sample: (2.5, 2.5)");
    const onSample = [["viz", "spectrum-plot"], ["viz", "bg-preview"], ["fitting", "results"]];
    onSample.forEach((key) => client.setQueryData(key, {}));
    click("Use as sample");
    await waitFor(() =>
      expect(onSample.map((key) => client.getQueryState(key)?.isInvalidated)).toEqual([true, true, true]),
    );
  });

  it("follows a sample that was picked elsewhere, and a new file", async () => {
    open();
    await screen.findByText("Sample: (2.5, 2.5)");
    server.picked = [0, 0];
    await act(() => client.invalidateQueries({ queryKey: ["data"] }));
    expect(await screen.findByText("Sample: (0, 0)")).toBeTruthy();
    await expectFields("0", "0");

    Object.assign(server, { xs: [10, 20, 30], ys: [7], picked: null });
    await act(() => client.invalidateQueries({ queryKey: ["data"] }));
    expect(await screen.findByText("Sample: (20, 7)")).toBeTruthy();
    await expectFields("20", "7");
  });

  it("reaches the last spectrum of a collection, and no further", async () => {
    open({ data_mode: "collection", num_spectra: 5, x_range: [0, 4] }, [0, 1, 2, 3, 4], [0]);
    expect(await screen.findByText("Sample: #2")).toBeTruthy();
    type("Spectrum #", "8");
    click("Use as sample");
    expect(await screen.findByText("Sample: #4")).toBeTruthy();
    await waitFor(() => expect(field("Spectrum #").value).toBe("4"));
  });

  it("calls the spectra of a collection as the file does", async () => {
    open({ data_mode: "collection", num_spectra: 3, x_range: [0, 2], spectrum_names: ["1L", "2L", "bulk"] }, [0, 1, 2], [0]);
    expect(await screen.findByText("Sample: #1 · 2L")).toBeTruthy();
    type("Spectrum #", "0");
    click("Show");
    expect(await screen.findByText(/#0 · 1L/)).toBeTruthy();
  });

  it.each([{ loaded: false }, { data_mode: "single" as const }])("is not there when there is nothing to choose from: %o", async (info) => {
    const { container } = open(info);
    await waitFor(() => expect(client.getQueryData(["data", "info"])).toBeTruthy());
    expect(container.innerHTML).toBe("");
    expect(api.getInitialSpectrum).not.toHaveBeenCalled();
  });
});
