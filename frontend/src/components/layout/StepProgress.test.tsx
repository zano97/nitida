// @vitest-environment jsdom
/**
 * The next step, in the sidebar and in the rail that takes its place when it is narrow. It
 * replaced a floating popup that covered the legend of the plot and proposed the first step
 * that was not done: someone who had fitted without a background was sent back to it.
 */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { DataInfoResponse } from "@/types/api";

const { getDataInfo } = vi.hoisted(() => ({ getDataInfo: vi.fn() }));
vi.mock("@/api/data", () => ({ getDataInfo }));
vi.mock("./QuickSpectrumViewer", () => ({ QuickSpectrumViewer: () => null }));
vi.mock("./UpdateBanner", () => ({ UpdateBanner: () => null }));

import { Sidebar } from "./Sidebar";
import { StepProgress } from "./StepProgress";
import { nextStep } from "./steps";

const background = { background_subtracted: true };
const crop = { has_crop: true };
const fit = { has_fit: true };
const results = { has_map_results: true };
const loaded = (done: Partial<DataInfoResponse> = {}): DataInfoResponse => ({
  loaded: true, data_mode: "map", ...done,
});

afterEach(cleanup);

describe("the step to suggest", () => {
  it.each<[string, DataInfoResponse | undefined, string | null]>([
    ["nothing is known yet", undefined, null],
    ["nothing is loaded", { loaded: false }, null],
    ["a file is loaded", loaded(), "Background"],
    ["the background is subtracted", loaded(background), "Crop"],
    ["the spectrum is cropped as well", loaded({ ...background, ...crop }), "Peak Fit"],
    ["the peaks are fitted as well", loaded({ ...background, ...crop, ...fit }), "Map"],
    ["everything is done", loaded({ ...background, ...crop, ...fit, ...results }), null],
    // Steps left out on purpose are not proposed again.
    ["it was cropped without a background", loaded(crop), "Peak Fit"],
    ["it was fitted without a background", loaded({ ...crop, ...fit }), "Map"],
    ["it was fitted without background and crop", loaded(fit), "Map"],
    ["it was fitted without a crop", loaded({ ...background, ...fit }), "Map"],
    ["the map was analysed without anything else", loaded(results), null],
    // The multivariate analysis is one of its own: it is neither proposed nor does it replace a step.
    ["there are only multivariate results", loaded({ mva_results: ["pca-1"] }), "Background"],
    ["there is everything", loaded({ ...background, ...crop, ...fit, ...results, mva_results: ["pca-1"] }), null],
    // Only a map has a map analysis.
    ["a single spectrum is loaded", loaded({ data_mode: "single" }), "Background"],
    ["a single spectrum is fitted", loaded({ data_mode: "single", ...fit }), null],
    ["a collection is fitted", loaded({ data_mode: "collection", ...background, ...crop, ...fit }), null],
  ])("when %s", (_when, info, label) => {
    expect(nextStep(info, "/settings")?.label ?? null).toBe(label);
  });

  it.each<[string, DataInfoResponse]>([
    ["/background", loaded()],
    ["/crop", loaded(background)],
    ["/fit", loaded(crop)],
    ["/map", loaded(fit)],
  ])("is not suggested on its own page %s", (page, info) => {
    expect(nextStep(info, "/")?.to).toBe(page);
    expect(nextStep(info, page)).toBeNull();
  });

  it("never leads back to a step that was left out", () => {
    expect(nextStep(loaded(), "/fit")).toBeNull();
    expect(nextStep(loaded(background), "/fit")).toBeNull();
    expect(nextStep(loaded(background), "/background")?.label).toBe("Crop");
  });
});

function Where() {
  return <output>{useLocation().pathname}</output>;
}
const show = (navigation: React.ReactElement, page: string) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={[page]}>
        {navigation}
        <Where />
      </MemoryRouter>
    </QueryClientProvider>,
  );

describe("the sidebar", () => {
  const step = (name: string | RegExp) => screen.findByRole<HTMLButtonElement>("button", { name });

  it("marks what is done and leads to the next step", async () => {
    getDataInfo.mockResolvedValue(loaded(background));
    show(<Sidebar />, "/background");
    fireEvent.click(await step(/03\s*Crop\s*Next/));
    expect(screen.getByRole("status").textContent).toBe("/crop");
    expect(screen.queryByText("Next")).toBeNull();
    expect((await step(/Background done/)).className).toBe("nav-item");
    expect((await step(/Crop/)).className).toBe("nav-item active");
    expect(screen.queryByRole("button", { name: /Multivariate done/ })).toBeNull();
  });

  it("marks the Multivariate page while it has a result", async () => {
    getDataInfo.mockResolvedValue(loaded({ mva_results: ["pca-1"] }));
    show(<Sidebar />, "/multivariate");
    expect((await step(/Multivariate done/)).className).toBe("nav-item active");
  });

  it.each<[NonNullable<DataInfoResponse["data_mode"]>, string | null, string | null]>([
    ["map", null, null],
    ["collection", "These spectra have no positions on a map", null],
    ["single", "One spectrum has no map", "One spectrum has nothing to be compared with"],
  ])("offers only what a %s can have, and says why", async (data_mode, map, multivariate) => {
    getDataInfo.mockResolvedValue(loaded({ data_mode, ...background, ...crop, ...fit }));
    show(<Sidebar />, "/fit");
    await step(/Peak Fit done/);
    for (const [name, problem] of [["Map", map], ["Multivariate", multivariate]] as const) {
      const button = await step(new RegExp(name));
      expect([button.disabled, button.title]).toEqual([!!problem, problem ?? name]);
    }
    expect(screen.queryAllByText("Next")).toHaveLength(data_mode === "map" ? 1 : 0);
  });
});

describe("the step rail", () => {
  const renderRail = (page: string) => show(<StepProgress />, page);

  it("leads to the next step and then stops suggesting it", async () => {
    getDataInfo.mockResolvedValue(loaded(background));
    renderRail("/background");
    fireEvent.click(await screen.findByRole("button", { name: "Next: Crop →" }));
    expect(screen.getByRole("status").textContent).toBe("/crop");
    expect(screen.queryByText(/^Next:/)).toBeNull();
  });

  it("keeps the suggestion out of the part that scrolls in a narrow window", async () => {
    getDataInfo.mockResolvedValue(loaded());
    renderRail("/");
    const chip = await screen.findByRole("button", { name: "Next: Background →" });
    expect(chip.closest(".steps")).toBeNull();
    expect(screen.getByRole("button", { name: "06 · Multivariate" }).closest(".steps")).not.toBeNull();
  });

  it("marks the steps that are done and the page that is open", async () => {
    getDataInfo.mockResolvedValue(loaded(background));
    renderRail("/fit");
    const classes = (name: string) => screen.getByRole("button", { name }).className;
    await waitFor(() => expect(classes("02 · Background")).toBe("step done"));
    expect(classes("03 · Crop")).toBe("step");
    expect(classes("04 · Peak Fit")).toBe("step active");
  });
});
