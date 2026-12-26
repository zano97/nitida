// @vitest-environment jsdom
/**
 * The page must never say "Applied" about something the server does not use.
 *
 * "Reset" used to change the page only: the server went on subtracting the old background
 * from every fit and map. And the chip stayed on "Applied" while the sliders were moved.
 * These tests run on the real store, because that is where "applied" is kept.
 */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { applyBackground, previewBackground, getDataInfo, chart, toastError } = vi.hoisted(() => {
  // Newer Node versions define their own, empty, localStorage: jsdom's never shows up.
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {}, removeItem: () => {} });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return {
    applyBackground: vi.fn(),
    previewBackground: vi.fn(),
    getDataInfo: vi.fn(),
    toastError: vi.fn(),
    // What the page last handed to the chart.
    chart: { props: {} as { figure?: any; onCursorClick?: (at: { x: number; y: number }) => void } },
  };
});
vi.mock("@/api/background", () => ({ applyBackground, previewBackground }));
vi.mock("@/api/data", () => ({ getDataInfo }));
vi.mock("sonner", () => ({ toast: { error: toastError } }));
vi.mock("@/components/charts/PlotlyChart", () => ({
  PlotlyChart: (props: any) => {
    chart.props = props;
    return null;
  },
}));

import { useAppStore } from "@/store/appStore";
import { DEFAULT_BG_PARAMS, type BackgroundParams } from "@/types/api";
import { BackgroundPage } from "./BackgroundPage";

const CHANGED = "Not applied yet";
const arPLS: BackgroundParams = { ...DEFAULT_BG_PARAMS, method: "arPLS" };

let serverHasBackground: boolean;

beforeEach(() => {
  vi.clearAllMocks();
  useAppStore.getState().resetPipeline();
  serverHasBackground = false;
  getDataInfo.mockImplementation(async () => ({
    loaded: true, data_mode: "map", shift_range: [200, 1000], background_subtracted: serverHasBackground,
  }));
  previewBackground.mockImplementation(async () => ({
    raman_shift: [200, 600, 1000], original: [10, 50, 12], background: [9, 11, 13], subtracted: [1, 39, -1],
  }));
  applyBackground.mockImplementation(async ({ params }) => {
    serverHasBackground = params.method !== "None";
    return { success: true, message: "" };
  });
});
afterEach(cleanup);

async function openPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <BackgroundPage />
    </QueryClientProvider>,
  );
  await screen.findByRole("button", { name: "Apply" });
  return client;
}

/** The page as it is after arPLS with one excluded region was applied. */
async function openApplied() {
  serverHasBackground = true;
  useAppStore.setState({
    backgroundParams: arPLS, excludedRegions: [[500, 540]], cosmicRayRemoval: false,
    appliedBackground: { params: arPLS, excluded_regions: [[500, 540]], cosmic_ray_removal: false },
  });
  await openPage();
  await screen.findByText("Applied");
}

const button = (name: string | RegExp) => screen.getByRole("button", { name });
const click = (name: string | RegExp) => fireEvent.click(button(name));
const choose = (method: RegExp) => fireEvent.click(screen.getByRole("radio", { name: method }));
const slider = (label: string) => screen.getByText(label).closest(".space-y-2")!.querySelector('[role="slider"]')!;
const type = (label: string, text: string) => {
  const field = screen.getByLabelText(label);
  fireEvent.change(field, { target: { value: text } });
  fireEvent.blur(field);
};
const clickChart = (x: number) => act(() => chart.props.onCursorClick!({ x, y: 0 }));

/** The next answer of the server comes when the test says so. */
function holdAnswer() {
  let answer!: () => void;
  let refuse!: () => void;
  applyBackground.mockImplementationOnce(
    () =>
      new Promise((resolve, reject) => {
        answer = () => {
          serverHasBackground = true;
          resolve({ success: true, message: "" });
        };
        refuse = () => reject(new Error("refused"));
      }),
  );
  return { answer: () => act(async () => answer()), refuse: () => act(async () => refuse()) };
}

describe("Reset", () => {
  it("tells the server, and changes the page once that has worked", async () => {
    await openApplied();
    const server = holdAnswer();
    click("Reset");
    await waitFor(() => expect(applyBackground).toHaveBeenCalledTimes(1));
    expect(applyBackground.mock.calls[0][0]).toEqual({
      params: { ...arPLS, method: "None" }, excluded_regions: [], cosmic_ray_removal: false,
    });
    expect(useAppStore.getState()).toMatchObject({ backgroundParams: { method: "arPLS" }, excludedRegions: [[500, 540]] });

    await server.answer();
    expect(useAppStore.getState()).toMatchObject({
      backgroundParams: { method: "None" }, excludedRegions: [], cosmicRayRemoval: false,
    });
    expect(screen.queryByText(/applied/i)).toBeNull();
  });
});

it.each(["Apply", "Reset"])("%s leaves the page as it is when the server did not do it", async (name) => {
  await openApplied();
  const server = holdAnswer();
  click(name);
  await waitFor(() => expect(applyBackground).toHaveBeenCalled());
  await server.refuse();
  await waitFor(() => expect(screen.getByRole<HTMLButtonElement>("button", { name }).disabled).toBe(false));
  expect(useAppStore.getState()).toMatchObject({
    backgroundParams: { method: "arPLS" }, excludedRegions: [[500, 540]],
  });
  expect(screen.getByText("Applied")).toBeTruthy();
});

it.each(["Apply", "Reset"])("%s refreshes everything that was made with the old background", async (name) => {
  serverHasBackground = name === "Reset";
  useAppStore.getState().setBackgroundParams(arPLS);
  const client = await openPage();
  // The Map page learns from its results that they are out of date.
  const made = [["viz", "fit-plot"], ["fitting", "results"], ["map", "results"], ["mva", "ref-spectrum"]];
  made.forEach((key) => client.setQueryData(key, {}));
  click(name);
  await waitFor(() => expect(made.filter((key) => !client.getQueryState(key)?.isInvalidated)).toEqual([]));
  // The step rail and the chip take from here whether a background is subtracted.
  await waitFor(() =>
    expect(client.getQueryData(["data", "info"])).toMatchObject({ background_subtracted: name !== "Reset" }));
});

describe("the chip", () => {
  it.each<[string, () => void]>([
    ["a parameter", () => fireEvent.keyDown(slider("Lambda (smoothness)"), { key: "ArrowRight" })],
    ["the method", () => choose(/^SNIP/)],
    ["the non-negative choice", () => fireEvent.click(screen.getByLabelText("Force non-negative result"))],
    ["the cosmic-ray choice", () => fireEvent.click(screen.getByLabelText("Remove cosmic rays"))],
    ["the regions, one more", () => click("Add region")],
    ["the regions, one less", () => click("Remove region")],
    ["the regions, none left", () => click("Remove all regions")],
  ])("no longer says Applied after a change of %s", async (_what, change) => {
    await openApplied();
    change();
    expect(screen.getByText(CHANGED)).toBeTruthy();
    expect(screen.queryByText("Applied")).toBeNull();
  });

  it("says Applied again when the page is back at what is in use", async () => {
    await openApplied();
    const there = (change: () => void) => {
      change();
      expect(screen.getByText(CHANGED)).toBeTruthy();
    };
    const back = (change: () => void) => {
      change();
      expect(screen.getByText("Applied")).toBeTruthy();
    };
    there(() => fireEvent.keyDown(slider("Lambda (smoothness)"), { key: "ArrowRight" }));
    back(() => fireEvent.keyDown(slider("Lambda (smoothness)"), { key: "ArrowLeft" }));
    there(() => click("Add region"));
    back(() => fireEvent.click(screen.getAllByRole("button", { name: "Remove region" })[1]));
    // Another method, with its own values, does not change those of the one in use.
    there(() => choose(/^SNIP/));
    fireEvent.keyDown(slider("Iterations"), { key: "ArrowRight" });
    choose(/^None/);
    choose(/^Rubberband/);
    there(() => fireEvent.keyDown(slider("Baseline points"), { key: "ArrowRight" }));
    back(() => choose(/^arPLS/));
  });

  it("says nothing without a method, whatever was tried before", async () => {
    await openPage();
    choose(/^Polynomial/);
    fireEvent.keyDown(slider("Polynomial degree"), { key: "ArrowRight" });
    click("Add region");
    expect(screen.getByText(CHANGED)).toBeTruthy();
    choose(/^None/);
    expect(screen.queryByText(/applied/i)).toBeNull();
    fireEvent.click(screen.getByLabelText("Remove cosmic rays"));
    expect(screen.getByText(CHANGED)).toBeTruthy();
  });

  it("says nothing about a file that was just loaded, until a method is chosen", async () => {
    await openPage();
    expect(screen.queryByText(/applied/i)).toBeNull();
    choose(/^arPLS/);
    expect(screen.getByText(CHANGED)).toBeTruthy();
    expect(screen.queryByText("Applied")).toBeNull();
  });

  it("says Applied after Apply, for what was sent", async () => {
    await openPage();
    choose(/^Rubberband/);
    click("Apply");
    expect(await screen.findByText("Applied")).toBeTruthy();
    expect(applyBackground.mock.calls[0][0].params.method).toBe("rubberband");
  });

  it("does not call a change made during the request applied", async () => {
    await openApplied();
    const server = holdAnswer();
    click("Apply");
    await waitFor(() => expect(applyBackground).toHaveBeenCalled());
    // Two requests at once could overtake each other.
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Reset" }).disabled).toBe(true);
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Applying…" }).disabled).toBe(true);
    fireEvent.keyDown(slider("Lambda (smoothness)"), { key: "ArrowRight" });
    await server.answer();
    expect(applyBackground.mock.calls[0][0].params.lambda_val).toBe(1e5);
    expect(useAppStore.getState().backgroundParams.lambda_val).toBe(1.3e5);
    expect(screen.getByText(CHANGED)).toBeTruthy();
  });
});

it("shows what the server works with after it applied a settings file, and calls it Applied", async () => {
  const client = await openPage();
  serverHasBackground = true;
  const params = { ...arPLS, ratio: 0.00005 };
  await act(async () => {
    useAppStore.getState().hydrateSettings({
      cosmic_ray_removal: false,
      background_subtraction: { enabled: true, params, excluded_regions: [[480, 560.25]] },
    });
    await client.invalidateQueries();
  });
  expect(await screen.findByText("Applied")).toBeTruthy();
  expect(screen.getByLabelText("Remove cosmic rays").getAttribute("aria-checked")).toBe("false");
  // Smaller than the slider goes, and still the number that is used.
  expect(["1e5", "0.00005", "480 – 560.25 cm⁻¹"].map((text) => !!screen.queryByText(text))).toEqual([true, true, true]);
  await waitFor(() =>
    expect(previewBackground).toHaveBeenLastCalledWith({
      params, excluded_regions: [[480, 560.25]], cosmic_ray_removal: false,
    }),
  );
});

describe("the preview", () => {
  it("asks for exactly what Apply sends, the cosmic-ray choice included", async () => {
    await openPage();
    fireEvent.click(screen.getByLabelText("Remove cosmic rays"));
    choose(/^arPLS/);
    click("Add region");
    click("Apply");
    await waitFor(() => expect(previewBackground).toHaveBeenLastCalledWith(applyBackground.mock.calls[0][0]));
    expect(applyBackground.mock.calls[0][0]).toEqual({
      params: arPLS, excluded_regions: [[440, 600]], cosmic_ray_removal: false,
    });
  });

  it("waits until a slider rests", async () => {
    await openPage();
    choose(/^Polynomial/);
    const shown = () => previewBackground.mock.lastCall![0].params;
    await waitFor(() => expect(shown().method).toBe("polynomial"));
    const asked = previewBackground.mock.calls.length;
    vi.useFakeTimers();
    try {
      for (let i = 0; i < 3; i++) {
        fireEvent.keyDown(slider("Polynomial degree"), { key: "ArrowRight" });
        act(() => { vi.advanceTimersByTime(250); });
      }
      expect(previewBackground).toHaveBeenCalledTimes(asked);
      act(() => { vi.advanceTimersByTime(50); });
      expect(previewBackground).toHaveBeenCalledTimes(asked + 1);
      expect(shown().degree).toBe(6);
    } finally {
      vi.useRealTimers();
    }
  });

  it("does not draw the chart again while a slider moves, only for a new region", async () => {
    await openApplied();
    await waitFor(() => expect(chart.props.figure).toBeTruthy());
    const { figure } = chart.props;
    fireEvent.keyDown(slider("Lambda (smoothness)"), { key: "ArrowRight" });
    expect(useAppStore.getState().backgroundParams.lambda_val).toBe(1.3e5);
    expect(chart.props.figure).toBe(figure);
    click("Add region");
    expect(chart.props.figure.layout.shapes.map((s: any) => [s.x0, s.x1])).toEqual([[500, 540], [440, 600]]);
  });

  it("shows the curves of the server, and the regions only where they count", async () => {
    await openApplied();
    await waitFor(() => expect(chart.props.figure).toBeTruthy());
    const { data, layout } = chart.props.figure;
    expect(data.map((t: any) => [t.name, t.y])).toEqual([
      ["Original", [10, 50, 12]], ["Background", [9, 11, 13]], ["Corrected", [1, 39, -1]],
    ]);
    expect(layout.shapes.map((s: any) => [s.x0, s.x1])).toEqual([[500, 540]]);
    choose(/^None/);
    expect(chart.props.figure.layout.shapes).toEqual([]);
    // The same mark on both figures is what makes Plotly keep the zoom.
    expect(layout.uirevision).toBeTruthy();
    expect(chart.props.figure.layout.uirevision).toBe(layout.uirevision);
  });
});

it("without a method shows the spectrum, and beside it only what a removed spike changes", async () => {
  const curves = () => chart.props.figure?.data.map((trace: any) => trace.name);
  previewBackground.mockImplementation(async ({ cosmic_ray_removal }) => ({
    raman_shift: [200, 600, 1000], original: [10, 900, 12], background: [0, 0, 0],
    subtracted: [10, cosmic_ray_removal ? 11 : 900, 12],
  }));
  await openPage();
  await waitFor(() => expect(curves()).toEqual(["Original", "Corrected"]));
  fireEvent.click(screen.getByLabelText("Remove cosmic rays"));
  await waitFor(() => expect(curves()).toEqual(["Original"]));
});

describe("the methods", () => {
  it("start with their own iterations and window", async () => {
    await openPage();
    const start = (name: RegExp) => {
      choose(name);
      const { iterations, window_size } = useAppStore.getState().backgroundParams;
      return { iterations, window_size };
    };
    expect(start(/^SNIP/)).toEqual({ iterations: 30, window_size: 5 });
    expect(start(/^Rolling Ball/)).toEqual({ iterations: 3, window_size: 50 });
    expect(start(/^arPLS/)).toMatchObject({ iterations: 10 });
  });

  it("say which way to move their sliders", async () => {
    await openPage();
    expect(screen.queryByText("Parameters")).toBeNull();
    choose(/^SNIP/);
    expect(screen.getByText(/^More iterations if wide peaks lose height, fewer if/)).toBeTruthy();
    choose(/^arPLS/);
    expect(screen.getByText(/^Raise lambda if/)).toBeTruthy();
    expect(screen.queryByText(/^More iterations/)).toBeNull();
  });

  it("keep what was set when the chosen one is clicked again", async () => {
    await openApplied();
    useAppStore.getState().setBackgroundParams({ iterations: 25 });
    choose(/^arPLS/);
    expect(useAppStore.getState()).toMatchObject({ backgroundParams: { iterations: 25 } });
  });

  it("can be compared: each one comes back as it was left, after Reset as it starts", async () => {
    await openPage();
    const now = () => shared(useAppStore.getState().backgroundParams);
    const shared = ({ iterations, window_size }: BackgroundParams) => [iterations, window_size];
    choose(/^SNIP/);
    fireEvent.keyDown(slider("Iterations"), { key: "ArrowRight" });
    fireEvent.keyDown(slider("Smoothing window"), { key: "ArrowRight" });
    expect(now()).toEqual([40, 7]);
    choose(/^Rolling Ball/);
    expect(now()).toEqual([3, 50]);
    choose(/^SNIP/);
    expect(now()).toEqual([40, 7]);
    click("Reset");
    await waitFor(() => expect(useAppStore.getState().backgroundParams.method).toBe("None"));
    choose(/^SNIP/);
    expect(now()).toEqual([30, 5]);
  });

  it("offer the smoothness of arPLS over seven powers of ten", async () => {
    await openPage();
    choose(/^arPLS/);
    expect(screen.getByText("1e5")).toBeTruthy();
    fireEvent.keyDown(slider("Lambda (smoothness)"), { key: "End" });
    expect(useAppStore.getState().backgroundParams.lambda_val).toBe(1e9);
    fireEvent.keyDown(slider("Lambda (smoothness)"), { key: "Home" });
    expect(useAppStore.getState().backgroundParams.lambda_val).toBe(1e2);
  });

  it("change the convergence ratio in steps of 0.0001, and show exactly the value that is used", async () => {
    await openPage();
    choose(/^arPLS/);
    fireEvent.keyDown(slider("Convergence ratio"), { key: "ArrowRight" });
    expect(useAppStore.getState().backgroundParams.ratio).toBe(0.0011);
    expect(screen.getByText("0.0011")).toBeTruthy();
  });

  it("show the smoothing window only while it smooths", async () => {
    await openPage();
    choose(/^SNIP/);
    expect(screen.getByText("Smoothing window")).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Apply smoothing"));
    expect(screen.queryByText("Smoothing window")).toBeNull();
  });
});

describe("excluded regions", () => {
  const regions = () => useAppStore.getState().excludedRegions;
  const openWithMethod = async () => {
    await openPage();
    choose(/^arPLS/);
  };

  it("are put in order, and take a comma or a point", async () => {
    await openWithMethod();
    type("Start (cm⁻¹)", "600,5");
    type("End (cm⁻¹)", "500.25");
    click("Add region");
    expect(regions()).toEqual([[500.25, 600.5]]);
    expect(screen.getByText("500.25 – 600.5 cm⁻¹")).toBeTruthy();
  });

  it("without any extent are refused with a message", async () => {
    await openWithMethod();
    type("Start (cm⁻¹)", "500");
    type("End (cm⁻¹)", "500");
    click("Add region");
    expect(regions()).toEqual([]);
    expect(toastError).toHaveBeenCalledWith("Start and end of the region are the same.");
  });

  it("can be drawn from right to left", async () => {
    await openWithMethod();
    click("Draw exclusion");
    clickChart(700.12837);
    expect(screen.getByText("Start: 700.13 cm⁻¹ — now click to set the END")).toBeTruthy();
    clickChart(620);
    // The numbers on the page, not more decimals than it shows.
    expect(regions()).toEqual([[620, 700.13]]);
    expect(button("Draw exclusion")).toBeTruthy();
  });

  it("are not drawn any more once the method is gone", async () => {
    await openWithMethod();
    click("Draw exclusion");
    clickChart(700);
    choose(/^None/);
    clickChart(620);
    choose(/^arPLS/);
    expect(button("Draw exclusion")).toBeTruthy();
    expect(regions()).toEqual([]);
  });
});
