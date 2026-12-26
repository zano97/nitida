// @vitest-environment jsdom
import type { QueryClient } from "@tanstack/react-query";
import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  return { getDataInfo: vi.fn(), getMapResults: vi.fn(), calculateCustomParameter: vi.fn(), removeCustomParameter: vi.fn() };
});
const toast = vi.hoisted(() => vi.fn());
vi.mock("sonner", () => ({ toast }));
vi.mock("@/api/map", () => server);
vi.mock("@/api/data", () => server);

import { CustomParameterCalculator, quickFormulas } from "./CustomParameterCalculator";
import { dataInfo, press, renderMap, results } from "./testing";
import type { MapResultsResponse, PeakShape } from "@/types/api";

describe("the area under a peak", () => {
  /** The formula of the calculator, computed as the server does: `log` is the natural logarithm. */
  const area = (shape: PeakShape, amp: number, fwhm: number, eta = NaN) => {
    const [, formula] = quickFormulas(shape, 1, ["E2g"]).find(([label]) => label === "Area of E2g")!;
    return new Function("peak1_amp", "peak1_fwhm", "peak1_eta", "sqrt", "log", "pi", `return ${formula}`)(
      amp, fwhm, eta, Math.sqrt, Math.log, Math.PI,
    );
  };
  // Half width 1: height · π. Standard deviation 1: height · √(2π).
  const gaussianFwhm = 2 * Math.sqrt(2 * Math.log(2));

  it("follows the shape of the map", () => {
    expect(area("lorentzian", 3, 2)).toBeCloseTo(3 * Math.PI, 10);
    expect(area("gaussian", 3, gaussianFwhm)).toBeCloseTo(3 * Math.sqrt(2 * Math.PI), 10);
    expect(area("voigt", 3, 2, 1)).toBeCloseTo(3 * Math.PI, 10);
    expect(area("voigt", 3, gaussianFwhm, 0)).toBeCloseTo(3 * Math.sqrt(2 * Math.PI), 10);
    expect(area("voigt", 3, 2, 0.5)).toBeCloseTo((area("lorentzian", 3, 2) + area("gaussian", 3, 2)) / 2, 10);
  });
});

it("one peak has no ratio and no distance", () => {
  expect(quickFormulas("lorentzian", 1, [""]).map(([label]) => label)).toEqual(["Area of Peak 1"]);
});

describe("the calculator", () => {
  const onCalculated = vi.fn();
  const formula = () => screen.getByLabelText<HTMLTextAreaElement>("Formula").value;
  let client: QueryClient;
  beforeEach(async () => {
    Object.values(server).forEach((request) => request.mockReset());
    onCalculated.mockReset();
    server.getDataInfo.mockResolvedValue(dataInfo);
    server.getMapResults.mockResolvedValue(results);
    client = renderMap(<CustomParameterCalculator onCalculated={onCalculated} />);
    press("Add custom parameter");
    await screen.findByRole("button", { name: "Peak 2 · FWHM" });
  });
  afterEach(cleanup);

  it("shows the names of the peaks and writes the parameters the server knows", () => {
    press("Peak 2 · FWHM");
    fireEvent.change(screen.getByLabelText("Formula"), { target: { value: `${formula()} /` } });
    screen.getByLabelText<HTMLTextAreaElement>("Formula").setSelectionRange(12, 12);
    press("E2g · FWHM");
    expect(formula()).toBe("peak2_fwhm / peak1_fwhm");
  });

  it("writes a parameter of the user the way a formula refers to it", async () => {
    client.setQueryData(["map", "results"], {
      ...results, available_parameters: ["I(D) / I(G)", "2D/G"], formula_names: ["I_D____I_G_", "_2D_G"],
    });
    fireEvent.click(await screen.findByRole("button", { name: "I(D) / I(G)" }));
    press("2D/G");
    expect(formula()).toBe("I_D____I_G_ _2D_G");
  });

  it("shows the formulas of the user, takes one back into the fields, removes one and brings it back", async () => {
    expect(screen.queryByText(/^Yours/)).toBeNull();
    client.setQueryData(["map", "results"], {
      ...results, own_formulas: { "A1g − E2g": "peak2_pos - peak1_pos", half: "A1g___E2g / 2" },
    });
    fireEvent.click(await screen.findByTitle("Change A1g − E2g"));
    expect(formula()).toBe("peak2_pos - peak1_pos");
    expect(screen.getByLabelText<HTMLInputElement>("Name (optional)").value).toBe("A1g − E2g");
    expect(screen.getByTitle("Change half").textContent).toBe("half = A1g___E2g / 2");
    server.removeCustomParameter.mockResolvedValue({ map_results_version: 4 });
    press("Remove half");
    await waitFor(() => expect(screen.queryByText(/^Yours/)).toBeNull());         // what the server answers now
    expect(server.removeCustomParameter.mock.calls[0][0]).toBe("half");
    const [message, { action }] = toast.mock.lastCall!;
    expect([message, action.label]).toEqual(["“half” removed", "Undo"]);
    server.calculateCustomParameter.mockResolvedValue({ parameter: "half", map_results_version: 5 });
    server.getMapResults.mockResolvedValue({ ...results, own_formulas: { half: "A1g___E2g / 2" }, map_results_version: 5 });
    action.onClick();
    await screen.findByTitle("Change half");
    expect(server.calculateCustomParameter.mock.calls[0][0]).toEqual({ name: "half", expression: "A1g___E2g / 2" });
  });

  it("calculates with Return in the field of the name, once there is a formula", async () => {
    server.calculateCustomParameter.mockResolvedValue({ parameter: "mine", map_results_version: 3 });
    const name = screen.getByLabelText("Name (optional)");
    fireEvent.change(name, { target: { value: "mine" } });
    fireEvent.keyDown(name, { key: "Enter" });
    press("Peak 2 − E2g · distance");
    fireEvent.keyDown(name, { key: "Enter" });
    await waitFor(() => expect(onCalculated).toHaveBeenCalledWith("mine"));
    expect(server.calculateCustomParameter).toHaveBeenCalledOnce();
    expect(server.calculateCustomParameter).toHaveBeenCalledWith({ expression: "peak2_pos - peak1_pos", name: "mine" });
  });

  it("hands over a new parameter when the map has it: a chart would refuse it before", async () => {
    const known = () => client.getQueryData<MapResultsResponse>(["map", "results"])!.available_parameters;
    onCalculated.mockImplementation((parameter) => expect(known()).toContain(parameter));
    server.calculateCustomParameter.mockResolvedValue({ parameter: "distance", map_results_version: 3 });
    press("Peak 2 − E2g · distance");
    fireEvent.change(screen.getByLabelText("Name (optional)"), { target: { value: "distance" } });
    server.getMapResults.mockResolvedValue({
      ...results, available_parameters: [...results.available_parameters, "distance"], map_results_version: 3,
    });
    press("Calculate");
    await waitFor(() => expect(onCalculated).toHaveBeenCalledWith("distance"));
    expect(server.calculateCustomParameter).toHaveBeenCalledWith({ expression: "peak2_pos - peak1_pos", name: "distance" });
    expect(onCalculated.mock.results[0].type).toBe("return");
  });
});
