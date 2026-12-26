// @vitest-environment jsdom
/** The range named on the page is the range the server crops to. */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { getDataInfo, setCrop, clearCrop, chart } = vi.hoisted(() => {
  // Newer Node versions define their own, empty, localStorage: jsdom's never shows up.
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {}, removeItem: () => {} });
  return {
    getDataInfo: vi.fn(async () => ({ loaded: true, data_mode: "map", shift_range: [200, 1000] })),
    setCrop: vi.fn(),
    clearCrop: vi.fn(),
    // What the page last handed to the chart.
    chart: { props: {} as { figure?: any; onCursorClick?: (at: { x: number; y: number }) => void } },
  };
});
vi.mock("@/api/fitting", () => ({ setCrop, clearCrop }));
vi.mock("@/api/data", () => ({ getDataInfo }));
vi.mock("@/api/visualization", () => ({ getSpectrumPlot: vi.fn(async () => ({ data: [], layout: {} })) }));
vi.mock("@/components/charts/PlotlyChart", () => ({
  PlotlyChart: (props: any) => {
    chart.props = props;
    return null;
  },
}));

import { useAppStore } from "@/store/appStore";
import { CropPage } from "./CropPage";

const ok = { success: true, message: "" };

beforeEach(() => {
  setCrop.mockReset().mockResolvedValue(ok);
  clearCrop.mockReset().mockResolvedValue(ok);
  useAppStore.getState().resetPipeline();
});
afterEach(cleanup);

async function openPage() {
  const client = new QueryClient();
  render(
    <QueryClientProvider client={client}>
      <CropPage />
    </QueryClientProvider>,
  );
  await screen.findByText("Full range: 200 – 1000 cm⁻¹");
  return client;
}

const button = (name: string) => screen.getByRole<HTMLButtonElement>("button", { name });
const apply = () => button("Apply crop");
/** Clickable again: the answer to the last request has arrived on the page. */
const ready = (name: string) => waitFor(() => expect(button(name).disabled).toBe(false));
const field = (label: string) => screen.getByLabelText<HTMLInputElement>(label);
const limits = () => [field("Min (cm⁻¹)").value, field("Max (cm⁻¹)").value];
const type = (label: string, text: string) => {
  fireEvent.change(field(label), { target: { value: text } });
  fireEvent.blur(field(label));
};
/** The next answer of the server comes when the test says so. */
function holdAnswer(request: typeof setCrop) {
  let answer!: (value: typeof ok) => void;
  request.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; }));
  return () => act(async () => answer(ok));
}

describe("CropPage", () => {
  it("takes limits with a comma or a point and names the applied range", async () => {
    await openPage();
    type("Min (cm⁻¹)", "350,5");
    type("Max (cm⁻¹)", "480.25");
    fireEvent.click(apply());
    expect(await screen.findByText("Crop: 350.5 – 480.25 cm⁻¹")).toBeTruthy();
    expect(setCrop).toHaveBeenCalledWith(350.5, 480.25);
    expect(useAppStore.getState().cropRange).toEqual([350.5, 480.25]);
  });

  it("does not send a minimum above the maximum, and says why", async () => {
    await openPage();
    expect(screen.queryByText("The minimum must be below the maximum.")).toBeNull();
    type("Min (cm⁻¹)", "500");
    for (const max of ["400", "500"]) {
      type("Max (cm⁻¹)", max);
      expect(screen.getByText("The minimum must be below the maximum.")).toBeTruthy();
      expect(apply().disabled).toBe(true);
    }
    type("Max (cm⁻¹)", "600");
    expect(screen.queryByText("The minimum must be below the maximum.")).toBeNull();
    expect(apply().disabled).toBe(false);
  });

  it("names what was sent, and keeps what was typed while the server was answering", async () => {
    const answer = holdAnswer(setCrop);
    await openPage();
    type("Min (cm⁻¹)", "300");
    fireEvent.click(apply());
    await waitFor(() => expect(setCrop).toHaveBeenCalledWith(300, 1000));
    type("Min (cm⁻¹)", "700");
    await answer();
    expect(await screen.findByText("Crop: 300 – 1000 cm⁻¹")).toBeTruthy();
    expect(useAppStore.getState().cropRange).toEqual([300, 1000]);
    expect(limits()).toEqual(["700", "1000"]);
  });

  it("sends one request at a time: two could overtake each other", async () => {
    await openPage();
    type("Min (cm⁻¹)", "300");
    fireEvent.click(apply());
    await screen.findByText("Crop: 300 – 1000 cm⁻¹");
    for (const [request, name] of [[setCrop, "Apply crop"], [clearCrop, "Reset"]] as const) {
      type("Min (cm⁻¹)", "350");
      await ready(name);
      const answer = holdAnswer(request);
      fireEvent.click(button(name));
      await waitFor(() => expect([button("Reset").disabled, apply().disabled]).toEqual([true, true]));
      await answer();
    }
    type("Min (cm⁻¹)", "400");
    await ready("Apply crop");
  });

  it("offers to apply only limits that are not in use yet", async () => {
    await openPage();
    expect(apply().disabled).toBe(true);
    type("Min (cm⁻¹)", "300");
    expect(apply().disabled).toBe(false);
    fireEvent.click(apply());
    await screen.findByText("Crop: 300 – 1000 cm⁻¹");
    await ready("Reset");
    expect(apply().disabled).toBe(true);
  });

  it("shows the limits of a settings file that is applied while the page is open", async () => {
    await openPage();
    type("Min (cm⁻¹)", "250");
    type("Max (cm⁻¹)", "900");
    fireEvent.click(apply());
    await screen.findByText("Crop: 250 – 900 cm⁻¹");
    act(() => useAppStore.getState().hydrateSettings({ spectrum_cropping: { enabled: true, params: [319.242, 502.5] } }));
    expect(screen.getByText("Crop: 319.24 – 502.5 cm⁻¹")).toBeTruthy();
    await waitFor(() => expect(limits()).toEqual(["319.242", "502.5"]));
  });

  it("goes back to the full range only when the server has done so", async () => {
    await openPage();
    type("Min (cm⁻¹)", "300");
    fireEvent.click(apply());
    clearCrop.mockRejectedValueOnce(new Error("refused"));
    await screen.findByText("Crop: 300 – 1000 cm⁻¹");
    await ready("Reset");
    fireEvent.click(button("Reset"));
    await waitFor(() => expect(clearCrop).toHaveBeenCalledTimes(1));
    await ready("Reset");
    expect(screen.getByText("Crop: 300 – 1000 cm⁻¹")).toBeTruthy();
    type("Min (cm⁻¹)", "350");
    type("Max (cm⁻¹)", "800");
    fireEvent.click(button("Reset"));
    expect(await screen.findByText("Full range: 200 – 1000 cm⁻¹")).toBeTruthy();
    expect(useAppStore.getState().cropRange).toEqual([null, null]);
    await waitFor(() => expect(limits()).toEqual(["200", "1000"]));
  });

  it("refreshes everything that was made with the old range, after Apply and after Reset", async () => {
    const client = await openPage();
    // The Map page learns from its results that they are out of date.
    const made = [["viz", "fit-plot"], ["fitting", "results"], ["map", "results"], ["mva", "ref-spectrum"]];
    type("Min (cm⁻¹)", "300");
    for (const name of ["Apply crop", "Reset"]) {
      made.forEach((key) => client.setQueryData(key, {}));
      const asked = getDataInfo.mock.calls.length;
      await screen.findByRole("button", { name });
      await ready(name);
      fireEvent.click(button(name));
      await waitFor(() => expect(made.filter((key) => !client.getQueryState(key)?.isInvalidated)).toEqual([]));
      await waitFor(() => expect(getDataInfo.mock.calls.length).toBe(asked + 1));
    }
  });

  it("keeps the zoom while the two limits are clicked", async () => {
    await openPage();
    await waitFor(() => expect(chart.props.figure).toBeTruthy());
    fireEvent.click(button("Select on chart"));
    const before = chart.props.figure.layout;
    act(() => chart.props.onCursorClick!({ x: 620.12837, y: 0 }));
    // The same mark on both figures is what makes Plotly keep the zoom.
    expect(before.uirevision).toBeTruthy();
    expect(chart.props.figure.layout.uirevision).toBe(before.uirevision);
    expect(screen.getByText("Start: 620.13 cm⁻¹ — click to set the END")).toBeTruthy();
    act(() => chart.props.onCursorClick!({ x: 450, y: 0 }));
    fireEvent.click(apply());
    // The numbers on the page, not more decimals than it shows.
    await waitFor(() => expect(setCrop).toHaveBeenCalledWith(450, 620.13));
  });

  it("gives up the clicks with Escape, unless that has closed a window", async () => {
    await openPage();
    fireEvent.click(button("Select on chart"));
    act(() => chart.props.onCursorClick!({ x: 620, y: 0 }));
    const closesWindow = (e: Event) => e.preventDefault();
    document.addEventListener("keydown", closesWindow, { capture: true, once: true });
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(screen.getByText("Start: 620 cm⁻¹ — click to set the END")).toBeTruthy();
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(button("Select on chart")).toBeTruthy();
    act(() => chart.props.onCursorClick!({ x: 450, y: 0 }));
    expect(limits()).toEqual(["200", "1000"]);
  });
});
