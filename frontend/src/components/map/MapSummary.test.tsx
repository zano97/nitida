// @vitest-environment jsdom
/** Nothing about the quality of a map is left for the user to discover by himself. */
import { cleanup, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  return { getDataInfo: vi.fn(), getMapResults: vi.fn() };
});
vi.mock("@/api/map", () => server);
vi.mock("@/api/data", () => server);

import { MapSummary } from "./MapSummary";
import { button, dataInfo, press, renderMap, results, run } from "./testing";
import type { MapLimits, MapResultsResponse, MapRunInfo } from "@/types/api";

const onPixelClick = vi.fn();
const show = async (info: Partial<MapRunInfo> = {}, others: Partial<MapResultsResponse> = {}) => {
  server.getMapResults.mockResolvedValue({ ...results, ...others, info: { ...run, ...info } });
  renderMap(<MapSummary onPixelClick={onPixelClick} />);
  await screen.findByText("Result");
};
/** The limits of the fixture with other numbers for one quantity of one peak. */
const limits = (peak: number, change: Partial<Record<keyof MapLimits, object>>) =>
  run.limits.map((entry, i) => (i !== peak ? entry : Object.fromEntries(
    Object.entries(entry).map(([name, limit]) => [name, { ...limit, ...change[name as keyof MapLimits] }]),
  ) as MapLimits));
const lines = () => screen.getAllByRole("listitem").map((line) => line.textContent);
const ADVICE = /Widen the limit on the Fit page/;

beforeEach(() => {
  onPixelClick.mockReset();
  server.getDataInfo.mockResolvedValue(dataInfo);
});
afterEach(cleanup);

describe("MapSummary", () => {
  it("is empty while there is no map", async () => {
    server.getDataInfo.mockResolvedValue({ ...dataInfo, has_map_results: false });
    const client = renderMap(<MapSummary onPixelClick={onPixelClick} />);
    await vi.waitFor(() => expect(client.getQueryData(["data", "info"])).toBeTruthy());
    expect(screen.queryByText("Result")).toBeNull();
    expect(server.getMapResults).not.toHaveBeenCalled();
  });

  it("counts the pixels without a fit, says why, and opens them", async () => {
    await show({}, { refitted_pixels: 2 });
    const value = (label: string) => screen.getByText(label).parentElement?.textContent;
    expect(value("Pixels fitted")).toBe("Pixels fitted11of 12");
    expect(value("Median R²")).toBe("Median R²0.9993");
    expect(value("Lowest R²")).toBe("Lowest R²0.9991");
    expect(value("Refitted by hand")).toBe("Refitted by hand2");
    expect(screen.getByText("1 pixel without a fit")).toBeTruthy();
    expect(lines()).toEqual(["1 pixel: the spectrum is flat"]);
    press("x 1.5, y 1");
    expect(onPixelClick).toHaveBeenCalledWith({ x: 1.5, y: 1 });
  });

  it("says what became of the user's own formulas, not under the reference spectrum", async () => {
    const told = '"A1g - E2g" follows its peaks, which have other numbers in this map: peak3_pos - peak1_pos';
    await show({ own_parameters: [told], pixels_failed: 0, failure_reasons: {}, failed_pixels: [] });
    expect(screen.getByText(/To check: your own parameters$/)).toBeTruthy();
    expect(lines()).toEqual(["Your own parameters:", told]);
  });

  it("lists the first failed pixels and sends to the heatmap for the others", async () => {
    await show({
      pixels: 100, pixels_fitted: 60, pixels_failed: 40,
      failure_reasons: { "the spectrum is flat": 39, "the fit did not produce a result": 1 },
      failed_pixels: Array.from({ length: 40 }, (_, i) => [i, 0] as [number, number]),
    });
    expect(lines()).toEqual(["39 pixels: the spectrum is flat", "1 pixel: the fit did not produce a result"]);
    expect(screen.getAllByRole("button")).toHaveLength(12);
    expect(button("x 11, y 0")).toBeTruthy();
    expect(screen.getByText("and 28 more: click the empty cells of the heatmap")).toBeTruthy();
  });

  it("names the values that stopped at a limit, and which limits the user typed", async () => {
    await show({
      pixels_failed: 0,
      limits: limits(0, {
        position: { pixels_at_limit: 3 },
        // Not always automatic: it may come from the free movement typed on the Fit page.
        fwhm: { user: false, max: 24, pixels_at_limit: 1 },
        // A spectrum may be normalised: two decimals would make this "0 to 0".
        amplitude: { user: true, min: 0, max: 0.00125, pixels_at_limit: 5, pixels_at_zero: 2 },
      }),
    });
    expect(lines()).toEqual([
      "E2g: no measurable height in 2 pixels. Its position and FWHM mean nothing there.",
      "E2g: the position stopped at your limit (373 to 393 cm⁻¹) in 3 pixels.",
      "E2g: the FWHM stopped at the limit (3 to 24 cm⁻¹) in 1 pixel.",
      "E2g: the height stopped at your limit (0 to 0.00125) in 5 pixels.",
    ]);
    expect(screen.getByText(ADVICE)).toBeTruthy();
  });

  it("calls a height of zero what it is: a peak that is not there, with no limit to widen", async () => {
    await show({ pixels_failed: 0, limits: limits(1, { amplitude: { user: true, max: 3000, pixels_at_zero: 4 } }) });
    expect(lines()).toEqual(["Peak 2: no measurable height in 4 pixels. Its position and FWHM mean nothing there."]);
    expect(screen.getByText(/To check: peaks without a measurable height$/)).toBeTruthy();
    expect(screen.queryByText(ADVICE)).toBeNull();
  });

  it("and so for a spike between two points, which alone gets as high as the automatic limit", async () => {
    await show({
      pixels_failed: 0, limits: limits(0, { amplitude: { pixels_at_limit: 3, pixels_off_scale: 3, pixels_at_zero: 4 } }),
    });
    expect(lines()).toEqual(["E2g: no measurable height in 7 pixels. Its position and FWHM mean nothing there."]);
    expect(screen.queryByText(ADVICE)).toBeNull();
  });

  it("does not take a spike for a pixel that stopped at the smallest height the user typed", async () => {
    await show({
      pixels_failed: 0,
      limits: limits(0, { amplitude: { user: true, min: 50, pixels_at_limit: 5, pixels_off_scale: 2 } }),
    });
    expect(lines()).toEqual([
      "E2g: no measurable height in 2 pixels. Its position and FWHM mean nothing there.",
      "E2g: the height stopped at your limit (at least 50) in 3 pixels.",
    ]);
  });

  it("tells where the baseline fell to its limit, which no limit on the Fit page can widen", async () => {
    await show({ pixels_failed: 0, baseline_at_limit: 7 });
    expect(screen.getByText(/To check: the baseline$/)).toBeTruthy();
    expect(lines()).toEqual([expect.stringMatching(/^The baseline went down to its limit, .* in 7 pixels: .* wider crop\.$/)]);
    expect(screen.queryByText(ADVICE)).toBeNull();
  });

  it("says which spectrum and which peaks the warnings of the fit are about", async () => {
    await show({
      pixels_failed: 0,
      warnings: ["Peak 1 (383.0 cm⁻¹) is not above the noise.", "Peak 2 stopped at the edge of its range."],
    });
    expect(lines()).toEqual([
      "Reference spectrum, fitted first (x 1, y 0.5):",
      "E2g (383.0 cm⁻¹) is not above the noise.", "Peak 2 stopped at the edge of its range.",
    ]);
  });
});
