import { describe, expect, it } from "vitest";

import type { FitResultResponse } from "@/types/api";
import type { FitExportMeta } from "./fitExport";
import { COMMA_DIALECT, SEMICOLON_DIALECT } from "@/lib/csvDialect";
import {
  buildFitResultsCsv,
  buildFitResultsJson,
  buildFitResultsXlsxRequest,
  fitExportFilename,
  fitExportMeta,
} from "./fitExport";

const fit = (): FitResultResponse => ({
  success: true,
  // [amp, pos, width, extra] × 2 + baseline
  popt: [900.5, 1350.25, 15.125, 0, 1300, 1581.75, 9.5, 0, 12.5],
  num_peaks: 2,
  r_squared: 0.98765,
  redchi: 1.2345,
  peaks: [
    { index: 1, amplitude: 900.5, position: 1350.25, sigma: 15.125, fwhm: 30.25, baseline: 0, eta: 1 },
    { index: 2, amplitude: 1300, position: 1581.75, sigma: 9.5, fwhm: 19, baseline: 0, eta: 1 },
  ],
  stats: { success: true, redchi: 1.2345, chisqr: 456.5, aic: -12.5, bic: -3.25, nfev: 88, r_squared: 0.98765 } as unknown as Record<string, number>,
  raman_shift: [],
  intensity: [],
  fitted: [],
  components: [],
  residuals: [],
});

/** Rows, with the leading BOM stripped — its presence is asserted on its own. */
const body = (csv: string) => csv.replace(/^\ufeff/, "");
const parse = (csv: string) => body(csv).trimEnd().split("\r\n").map((l) => l.split(","));

describe("buildFitResultsCsv", () => {
  it("writes one row per peak with fit-level values repeated (lorentzian)", () => {
    const csv = buildFitResultsCsv(fit(), { method: "lmfit", peakShape: "lorentzian", sampleCoords: [2, 3.5] });
    const [header, r1, r2, ...rest] = parse(csv);
    expect(rest).toEqual([]);
    expect(csv.endsWith("\r\n")).toBe(true);
    expect(header).toEqual([
      "peak", "assignment", "position_cm-1", "amplitude", "fwhm_cm-1", "hwhm_cm-1", "baseline",
      "r_squared", "reduced_chi2", "chi2", "aic", "bic", "method", "peak_shape", "sample_x", "sample_y",
    ]);
    expect(r1).toEqual([
      "1", "", "1350.25", "900.5", "30.25", "15.125", "12.5",
      "0.98765", "1.2345", "456.5", "-12.5", "-3.25", "lmfit", "lorentzian", "2", "3.5",
    ]);
    expect(r2.slice(0, 6)).toEqual(["2", "", "1581.75", "1300", "19", "9.5"]);
    expect(r2.slice(6)).toEqual(r1.slice(6));
    expect(csv).not.toContain("true"); // stats.success must not leak into numeric cells
  });

  it("names the width column per shape and adds eta only for voigt", () => {
    const g = parse(buildFitResultsCsv(fit(), { method: "curve_fit", peakShape: "gaussian" }))[0];
    expect(g).toContain("sigma_cm-1");
    expect(g).not.toContain("eta");

    const f = fit();
    f.peaks[0].eta = 0.4;
    f.peaks[1].eta = 0.75;
    const [header, r1, r2] = parse(buildFitResultsCsv(f, { method: "lmfit", peakShape: "voigt" }));
    expect(header.slice(0, 7)).toEqual(["peak", "assignment", "position_cm-1", "amplitude", "fwhm_cm-1", "eta", "baseline"]);
    expect(header).not.toContain("hwhm_cm-1");
    expect(r1[5]).toBe("0.4");
    expect(r2[5]).toBe("0.75");
  });

  it("leaves missing / non-finite values and unknown coordinates empty", () => {
    const f = fit();
    f.peaks[0].fwhm = Number.NaN;
    f.r_squared = undefined;
    f.stats = undefined;
    f.popt = f.popt.slice(0, 8); // no global baseline slot
    const [header, r1] = parse(buildFitResultsCsv(f, { method: "lmfit", peakShape: "lorentzian", sampleCoords: null }));
    const at = (name: string) => r1[header.indexOf(name)];
    expect(at("fwhm_cm-1")).toBe("");
    expect(at("baseline")).toBe("");
    expect(at("r_squared")).toBe("");
    expect(at("chi2")).toBe("");
    expect(at("reduced_chi2")).toBe("1.2345"); // still taken from fit.redchi
    expect(at("sample_x")).toBe("");
    expect(r1.length).toBe(header.length);
  });

  it("quotes user assignments that contain separators", () => {
    const csv = buildFitResultsCsv(fit(), {
      method: "lmfit", peakShape: "lorentzian",
      assignments: { 0: 'D band, "defect"', 1: " G band " },
    });
    const lines = body(csv).trimEnd().split("\r\n");
    expect(lines[1].startsWith('1,"D band, ""defect""",1350.25,')).toBe(true);
    expect(lines[2].startsWith("2,G band,1581.75,")).toBe(true);
  });
});

// Excel in Italy, Belgium, France … splits on ";" and reads "," as the decimal
// mark, so a comma CSV arrives there in a single column.
describe("buildFitResultsCsv in the semicolon dialect", () => {
  const meta: FitExportMeta = { method: "lmfit", peakShape: "lorentzian", sampleCoords: [2, 3.5] };

  it("defaults to the comma dialect, byte for byte as before", () => {
    const today = buildFitResultsCsv(fit(), meta);
    expect(buildFitResultsCsv(fit(), meta, COMMA_DIALECT)).toBe(today);
    // No byte-order mark on the default file. It would fix Excel's decoding but
    // break readers that were never broken — Python's csv.DictReader would report
    // the first column as "\ufeffpeak", R's read.csv as "ï..peak". Only a user who
    // asks for the ";" dialect is aiming at a spreadsheet, and only they get one.
    expect(today.startsWith("\ufeff")).toBe(false);
    expect(today.split("\r\n")[0]).toBe(
      "peak,assignment,position_cm-1,amplitude,fwhm_cm-1,hwhm_cm-1,baseline,"
      + "r_squared,reduced_chi2,chi2,aic,bic,method,peak_shape,sample_x,sample_y",
    );
    expect(today).toContain(",1350.25,");
  });

  it("moves the delimiter AND the decimal mark together", () => {
    const csv = buildFitResultsCsv(fit(), meta, SEMICOLON_DIALECT);
    // Windows Excel would otherwise decode a "Γ band" label with the local ANSI
    // code page and show mojibake.
    expect(csv.startsWith("\ufeff")).toBe(true);
    const [header, r1] = body(csv).trimEnd().split("\r\n").map((l) => l.split(";"));
    expect(header).toEqual([
      "peak", "assignment", "position_cm-1", "amplitude", "fwhm_cm-1", "hwhm_cm-1", "baseline",
      "r_squared", "reduced_chi2", "chi2", "aic", "bic", "method", "peak_shape", "sample_x", "sample_y",
    ]);
    expect(r1).toEqual([
      "1", "", "1350,25", "900,5", "30,25", "15,125", "12,5",
      "0,98765", "1,2345", "456,5", "-12,5", "-3,25", "lmfit", "lorentzian", "2", "3,5",
    ]);
    // ";" with "." numbers would split into columns but land as TEXT in that Excel
    expect(csv).not.toContain("1350.25");
  });

  it("quotes on the delimiter in use, not on a comma that is now a decimal mark", () => {
    const csv = buildFitResultsCsv(
      fit(),
      { ...meta, assignments: { 0: "D band; defect", 1: "G band, graphite" } },
      SEMICOLON_DIALECT,
    );
    const lines = body(csv).trimEnd().split("\r\n");
    expect(lines[1].startsWith('1;"D band; defect";1350,25;')).toBe(true);
    // a comma is ordinary text here — quoting it would be wrong, and every number
    // this file holds would have to be quoted too
    expect(lines[2].startsWith("2;G band, graphite;1581,75;")).toBe(true);
  });

  it("still leaves a missing value empty rather than turning it into a zero", () => {
    const f = fit();
    f.peaks[0].fwhm = Number.NaN;
    const [header, r1] = body(buildFitResultsCsv(f, { ...meta, sampleCoords: null }, SEMICOLON_DIALECT))
      .trimEnd().split("\r\n").map((l) => l.split(";"));
    expect(r1[header.indexOf("fwhm_cm-1")]).toBe("");
    expect(r1[header.indexOf("sample_x")]).toBe("");
  });
});

describe("buildFitResultsJson", () => {
  it("round-trips with nulls instead of NaN", () => {
    const f = fit();
    f.peaks[1].amplitude = Number.NaN;
    const out = JSON.parse(
      buildFitResultsJson(f, { method: "lmfit", peakShape: "voigt", sampleCoords: [1, 2], dataMode: "single", assignments: ["D"] }),
    );
    expect(out.peak_shape).toBe("voigt");
    expect(out.method).toBe("lmfit");
    expect(out.data_mode).toBe("single");
    expect(out.sample_coords).toEqual([1, 2]);
    expect(out.num_peaks).toBe(2);
    expect(out.baseline).toBe(12.5);
    expect(out.peaks).toHaveLength(2);
    expect(out.peaks[0]).toEqual({ peak: 1, assignment: "D", position: 1350.25, amplitude: 900.5, fwhm: 30.25, eta: 1 });
    expect(out.peaks[1].amplitude).toBeNull();
    expect(out.peaks[1].assignment).toBeNull();
    expect(out.stats.success).toBe(true);
    expect(out.stats.nfev).toBe(88);
    expect(out.popt).toHaveLength(9);
    expect(typeof out.exported_at).toBe("string");
  });
});

describe("fitExportFilename", () => {
  it("tags the fitted point when it is known", () => {
    expect(fitExportFilename({ sampleCoords: null }, "csv")).toBe("nitida_fit_results.csv");
    expect(fitExportFilename({ sampleCoords: [12.5, 3] }, "json")).toBe("nitida_fit_results_x12p5_y3.json");
    expect(fitExportFilename({ sampleCoords: [-1.25, 0] }, "csv")).toBe("nitida_fit_results_xm1p25_y0.csv");
  });

  it("names the Excel file like the CSV / JSON", () => {
    expect(fitExportFilename({ sampleCoords: [12.5, 3] }, "xlsx")).toBe("nitida_fit_results_x12p5_y3.xlsx");
    expect(fitExportFilename({}, "xlsx")).toBe("nitida_fit_results.xlsx");
  });
});

// Review finding: results were labelled with the CURRENTLY selected sample point and
// the live method / shape selectors, all of which can change after a fit.
describe("fitExportMeta — label results with what was actually fitted", () => {
  // What the page shows NOW: the user moved on to another pixel and flipped both selectors.
  const live = { method: "curve_fit", peakShape: "gaussian", sampleCoords: [9, 9], dataMode: "map" } as const;

  it("takes method, shape and sample point from the fit-time context, not the live UI", () => {
    const f = {
      ...fit(),
      fit_context: {
        method: "lmfit", peak_shape: "voigt", sample_coords: [2, 3.5], sample_is_default: false,
        data_mode: "collection", fitted_at: "2026-09-17T08:00:00+00:00",
      },
    } as FitResultResponse;
    const meta = fitExportMeta(f, { ...live, sampleCoords: [9, 9] }, ["D", "G"]);
    expect(meta).toEqual({
      method: "lmfit", peakShape: "voigt", sampleCoords: [2, 3.5], dataMode: "collection", assignments: ["D", "G"],
    });

    const [header, r1] = parse(buildFitResultsCsv(f, meta));
    const at = (name: string) => r1[header.indexOf(name)];
    expect([at("method"), at("peak_shape"), at("sample_x"), at("sample_y")]).toEqual(["lmfit", "voigt", "2", "3.5"]);
    expect(header).toContain("eta"); // the voigt layout, although the selector says gaussian
    expect(fitExportFilename(meta, "csv")).toBe("nitida_fit_results_x2_y3p5.csv");
    expect(JSON.parse(buildFitResultsJson(f, meta)).sample_coords).toEqual([2, 3.5]);
  });

  it("never substitutes the live selection for an unknown fitted point", () => {
    const f = { ...fit(), fit_context: { method: "lmfit", peak_shape: "lorentzian", sample_coords: null } } as FitResultResponse;
    expect(fitExportMeta(f, { ...live, sampleCoords: [9, 9] }).sampleCoords).toBeNull();
    const bad = { ...fit(), fit_context: { method: "lmfit", peak_shape: "lorentzian", sample_coords: [1, Number.NaN] } } as unknown as FitResultResponse;
    expect(fitExportMeta(bad, { ...live, sampleCoords: [9, 9] }).sampleCoords).toBeNull();
  });

  it("falls back to the page state only for a result without context", () => {
    expect(fitExportMeta(fit(), { ...live, sampleCoords: [9, 9] })).toEqual({
      method: "curve_fit", peakShape: "gaussian", sampleCoords: [9, 9], dataMode: "map", assignments: undefined,
    });
    expect(fitExportMeta({ fit_context: null }, { method: "lmfit", peakShape: "voigt" })).toEqual({
      method: "lmfit", peakShape: "voigt", sampleCoords: null, dataMode: null, assignments: undefined,
    });
  });
});

describe("buildFitResultsXlsxRequest", () => {
  it("sends the same labels and metadata the CSV uses", () => {
    const f = fit();
    f.peaks[1].assignment = "G (literature)";
    const body = buildFitResultsXlsxRequest(
      f,
      { method: "lmfit", peakShape: "lorentzian", sampleCoords: [2, 3.5], assignments: { 0: " D band " } },
      "  BEC_Gr_2.txt ",
    );
    expect(body).toEqual({
      labels: ["D band", "G (literature)"],
      method: "lmfit",
      peak_shape: "lorentzian",
      sample_coords: [2, 3.5],
      data_label: "BEC_Gr_2.txt",
    });
  });

  it("uses nulls for unknowns and omits an empty data label", () => {
    const body = buildFitResultsXlsxRequest(fit(), { method: "curve_fit", peakShape: "voigt", sampleCoords: null }, "  ");
    expect(body).toEqual({ labels: [null, null], method: "curve_fit", peak_shape: "voigt", sample_coords: null });
  });
});
