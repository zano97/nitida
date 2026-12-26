import { describe, expect, it } from "vitest";
import { availableParameter, figureLabel, parameterLabel, peakName, quantityOf, withPeakNames } from "./parameterNames";

const names = ["A1g", "E2g", ""];

describe("parameterLabel", () => {
  it("uses the name of the peak, or its number when it has none", () => {
    expect(["peak2_fwhm", "peak1_pos", "peak3_amp", "peak3_eta"].map((p) => parameterLabel(p, names))).toEqual([
      "E2g · FWHM", "A1g · position", "Peak 3 · height", "Peak 3 · Lorentzian share η",
    ]);
    expect(parameterLabel("peak12_fwhm", [])).toBe("Peak 12 · FWHM");
  });

  it("names the statistics and the ratios, and leaves the user's own parameters alone", () => {
    expect(["r_squared", "fit_redchi", "noise", "ratio_p2_p3", "area_D", "peak1_area"].map((p) => parameterLabel(p, names)))
      .toEqual(["R²", "Reduced χ²", "Noise of the spectrum", "E2g / Peak 3 · height ratio", "area_D", "peak1_area"]);
  });

  it("tells two peaks with the same name apart", () => {
    expect(peakName(0, ["D", "G", "D"])).toBe("D (peak 1)");
    expect(peakName(1, ["D", "G", "D"])).toBe("G");
    expect(parameterLabel("peak3_pos", ["D", "G", "D"])).toBe("D (peak 3) · position");
  });

  it("adds the unit in a figure, and leaves the user's own parameters to the server", () => {
    expect(["peak1_pos", "peak1_fwhm", "peak1_amp", "r_squared", "my_pos"].map((p) => figureLabel(p, names)))
      .toEqual(["A1g · position (cm⁻¹)", "A1g · FWHM (cm⁻¹)", "A1g · height", "R²", undefined]);
  });
});

it("a message of the server gets the names of the peaks it is about", () => {
  expect(withPeakNames("Peak 2 is weaker than Peak 12 and Peak 3.", names)).toBe("E2g is weaker than Peak 12 and Peak 3.");
  expect(withPeakNames("Peak 1 stopped.", ["D", "D"])).toBe("D (peak 1) stopped.");
});

describe("quantityOf", () => {
  const formulas = { mine: "peak1_pos", twice: "mine * 2", "2D/G": "ratio_p1_p2", percent: "100 * _2D_G" };
  const written = { mine: "mine", twice: "twice", "2D/G": "_2D_G", percent: "percent" };
  const same = (parameter: string, peakIds: string[], others: Record<string, string>) =>
    quantityOf(parameter, peakIds, { ...formulas, ...others }, written) === quantityOf(parameter, ["a", "b"], formulas, written);

  it("follows the peaks, whatever their numbers are in this map", () => {
    expect(quantityOf("peak2_pos", ["a", "b"], formulas, written)).toBe(quantityOf("peak1_pos", ["b", "c"], formulas, written));
    expect(quantityOf("ratio_p1_p2", ["a", "b"], {}, {})).not.toBe(quantityOf("ratio_p1_p2", ["b", "a"], {}, {}));
    expect(same("mine", ["b", "a"], { mine: "peak2_pos" })).toBe(true);
    expect(same("2D/G", ["b", "a"], { "2D/G": "(peak2_amp / peak1_amp)" })).toBe(true);
  });

  it("may be asked for a new parameter before the page has its formula", () => {
    // Every object of JavaScript has the last two.
    for (const name of ["area", "constructor", "toString"]) expect(quantityOf(name, ["a"], {}, {})).toBe(name);
  });

  it("is another one when a formula has changed, also inside of it", () => {
    expect(same("mine", ["a", "b"], { mine: "peak2_pos" })).toBe(false);
    expect(same("twice", ["a", "b"], { mine: "peak2_pos" })).toBe(false);
    expect(same("percent", ["a", "b"], { "2D/G": "peak2_amp / peak1_amp" })).toBe(false);
    expect(same("twice", ["a", "b"], { "2D/G": "peak1_eta" })).toBe(true);
    expect(same("twice", ["b", "a"], { mine: "peak2_pos" })).toBe(true);
    expect(same("percent", ["b", "a"], { "2D/G": "(peak2_amp / peak1_amp)" })).toBe(true);
  });

  // As `identifier` of the engine writes them, and as the user may type them.
  it.each([["π-shift", "pi_shift", "π_shift·2"], ["in", "_in", "_in·2"], ["Δµ", "Δμ", "2·Δµ"], ["2×D", "_2_D", "_2_D×2"]])(
    "reads %s in the formula of another parameter", (name, called, formula) => {
      const quantity = (inner: string, peakIds: string[]) =>
        quantityOf("outer", peakIds, { [name]: inner, outer: formula }, { [name]: called, outer: "outer" });
      expect(quantity("peak1_pos", ["a", "b"])).toBe(quantity("peak2_pos", ["b", "a"]));
      expect(quantity("peak1_pos", ["a", "b"])).not.toBe(quantity("peak2_pos", ["a", "b"]));
      expect(quantity("100·peak1_pos", ["a", "b"])).toBe(quantity("100·peak2_pos", ["b", "a"]));
    });
});

describe("quantityOf a parameter called like the function in its formula", () => {
  // The engine takes these: a name in front of a parenthesis is a function there.
  const formulas = { log: "log(peak1_amp)", max: "peak1_amp / max (peak1_amp)", twice: "log(log) + 2 * max" };
  const quantity = (parameter: string, peakIds: string[], others = {}) =>
    quantityOf(parameter, peakIds, { ...formulas, ...others }, { log: "log", max: "max", twice: "twice" });

  it("reads the function as a function", () => {
    expect(quantity("log", ["a"])).toBe("log = log(a_amp)");
    expect(quantity("max", ["a"])).toBe("max = a_amp / max (a_amp)");
    expect(quantity("twice", ["a"])).toBe("twice = log((log(a_amp))) + 2 * (a_amp / max (a_amp))");
    expect(quantity("twice", ["a"], { log: "log(peak1_fwhm)" })).not.toBe(quantity("twice", ["a"]));
  });

  it("does not go round in a circle, whatever it is given", () => {
    expect(quantity("log", ["a"], { log: "2 * log" })).toBe("log = 2 * log");
    expect(quantity("log", ["a"], { log: "2 * max", max: "log + 1" })).toBe("log = 2 * (log + 1)");
  });
});

describe("availableParameter", () => {
  it("falls back to the first parameter when the new map has not got the chosen one", () => {
    expect(availableParameter("peak3_eta", ["peak1_pos", "r_squared"])).toBe("peak1_pos");
    expect(availableParameter("r_squared", ["peak1_pos", "r_squared"])).toBe("r_squared");
    expect(availableParameter(null, ["peak1_pos"])).toBe("peak1_pos");
    expect(availableParameter("r_squared", [])).toBeNull();
  });
});
