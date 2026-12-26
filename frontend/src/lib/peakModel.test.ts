import { describe, expect, it } from "vitest";

import type { FitResultResponse, FitSpec, MapRunInfo } from "@/types/api";
import {
  adoptFit,
  buildFitSettings,
  buildPeakModel,
  differsFromFit,
  fitPeakNames,
  fromFitSettings,
  inkOn,
  invalidLimits,
  makePeak,
  mapPeakNames,
  rigidLimits,
  typicalWidth,
  widthAt,
  type FitModelState,
  type PeakRow,
} from "./peakModel";

const state = (peaks: PeakRow[], more: Partial<FitModelState> = {}): FitModelState => ({
  peaks, fitMethod: "lmfit", peakShape: "lorentzian", useRigidConstraints: false, maxShift: null, ...more,
});
const detection = { peakSensitivity: 0.05, minPeakWidth: 0, detectCount: null };

/** What the server stores as the request of a fit. */
const recorded = (s: FitModelState): FitSpec => {
  const model = JSON.parse(JSON.stringify(buildPeakModel(s)));
  return {
    num_peaks: model.num_peaks, method: model.method, peak_shape: model.peak_shape,
    peaks: model.peaks.map((p: { position: number; width: number }) => ({ position: p.position, width: p.width })),
    labels: model.peaks.map((p: { assignment?: string }) => p.assignment ?? null),
    use_rigid_constraints: !!model.use_rigid_constraints,
    rigid_constraints: model.rigid_constraints ?? {},
    max_shift: model.max_shift ?? null,
  };
};

const fitOf = (s: FitModelState, found: [number, number][], fittedAt = "2026-12-24T10:00:00+00:00") =>
  ({
    peaks: found.map(([position, fwhm]) => ({ position, fwhm, amplitude: 100 })),
    spec: recorded(s),
    fit_context: { method: s.fitMethod, peak_shape: s.peakShape, sample_coords: [0, 0], fitted_at: fittedAt },
  }) as unknown as FitResultResponse;

const mapOf = (s: FitModelState, found: number[], rows = s.peaks.map((row) => row.id)) =>
  ({ spec: recorded(s), rows, reference: { peaks: found.map((position) => ({ position })) } }) as unknown as MapRunInfo;

describe("rigid limits", () => {
  it("proposes limits around the start value and leaves the height free", () => {
    expect(rigidLimits(makePeak({ position: 383, width: 6 }))).toEqual({
      position: [373, 393], width: [3, 12], amplitude: [null, null],
    });
    expect(rigidLimits(makePeak({ position: 385.85, width: 4.42 }))).toMatchObject({ position: [375, 396], width: [2.21, 8.84] });
  });

  it("keeps what the user typed and fills only the open end", () => {
    const peak = makePeak({ position: 383, width: 6, limits: { position: [380, null], amplitude: [0, 3000] } });
    expect(rigidLimits(peak)).toEqual({ position: [380, 393], width: [3, 12], amplitude: [0, 3000] });
  });

  it("fills an open end from inside the typed one when the start is outside of it", () => {
    // Start at 350, minimum 380: "350 + 10" would be a maximum below the minimum.
    expect(rigidLimits(makePeak({ position: 350, limits: { position: [380, null] } })).position).toEqual([380, 390]);
    expect(rigidLimits(makePeak({ position: 350, width: 30, limits: { width: [null, 10] } })).width).toEqual([5, 10]);
  });

  it("reports a minimum above the maximum", () => {
    expect(invalidLimits(makePeak({ position: 383, limits: { position: [390, 380], width: [2, null] } }))).toEqual(["position"]);
  });
});

describe("buildPeakModel", () => {
  // The numbers the tester typed for the MoS2 film.
  const rows = [
    makePeak({ position: 383, width: 5, label: "E2g", limits: { amplitude: [0, 3000], position: [380, 386], width: [2, 15] } }),
    makePeak({ position: 395, width: 5, enabled: false, limits: { position: [1, 2] } }),
    makePeak({ position: 408, width: 6, limits: { position: [400, 415], width: [2.5, 15] } }),
  ];

  it("numbers the limits by the peaks that are really sent, not by table row", () => {
    const model = buildPeakModel(state(rows, { useRigidConstraints: true, maxShift: 7 }));
    expect(model).toEqual({
      num_peaks: 2, method: "lmfit", peak_shape: "lorentzian",
      peaks: [{ position: 383, width: 5, assignment: "E2g" }, { position: 408, width: 6 }],
      use_rigid_constraints: true,
      rigid_constraints: {
        "0": { amplitude: [0, 3000], position: [380, 386], width: [2, 15] },
        "1": { position: [400, 415], width: [2.5, 15] },
      },
    });
  });

  it("sends the largest shift instead of limits when they are off", () => {
    const model = buildPeakModel(state(rows, { maxShift: 7 }));
    expect(model.max_shift).toBe(7);
    expect(model).not.toHaveProperty("rigid_constraints");
  });
});

describe("presets", () => {
  const rows = Array.from({ length: 12 }, (_, i) =>
    makePeak({
      position: 300 + 20.25 * i, width: 5 + i, label: i % 3 ? "" : `peak ${i}`, enabled: i !== 4,
      limits: i % 2 ? { position: [295 + 20 * i, null], amplitude: [null, 500 * i] } : { width: [2, 30] },
    }),
  );

  it("bring back exactly the same fit, also with a switched-off peak in the middle", () => {
    const before = {
      ...state(rows, { useRigidConstraints: true, peakShape: "voigt", fitMethod: "curve_fit" }), ...detection, detectCount: 4,
    };
    const file = JSON.parse(JSON.stringify(buildFitSettings(before)));
    const after = { ...state([]), ...detection, ...fromFitSettings(file) };
    expect(buildPeakModel(after)).toEqual(buildPeakModel(before));
    expect(after.detectCount).toBe(4);
    expect(after.peaks.map((p) => p.enabled)).toEqual(rows.map((p) => p.enabled));
    expect(after.peaks.map((p) => p.limits)).toEqual(rows.map((p) => p.limits));
  });

  it("change only what they say: a file of an older version has no peaks, no shape and no limits", () => {
    expect(fromFitSettings({ method: "lmfit", num_peaks: 8, peaks: [] })).toEqual({ fitMethod: "lmfit", detectCount: 8 });
    expect(fromFitSettings({ max_shift: null, use_rigid_constraints: false, num_peaks: null }))
      .toEqual({ maxShift: null, useRigidConstraints: false, detectCount: null });
  });
});

describe("comparing the table with a fit", () => {
  const rows = [makePeak({ position: 383.123, width: 5, limits: { position: [380, 386] } }), makePeak({ position: 408, width: 6 })];

  it.each([true, false])("finds nothing to refit right after a fit (rigid: %s)", (useRigidConstraints) => {
    const s = state(rows, { useRigidConstraints });
    expect(differsFromFit(buildPeakModel(s), recorded(s))).toBe(false);
  });

  it("notices every change that would change the fit, and only those", () => {
    const rigid = state(rows, { useRigidConstraints: true });
    const spec = recorded(rigid);
    const with0 = (patch: Partial<PeakRow>) => ({ ...rigid, peaks: [{ ...rows[0], ...patch }, rows[1]] });
    expect(differsFromFit(buildPeakModel(with0({ label: "E2g" })), spec)).toBe(false);
    expect(differsFromFit(buildPeakModel(with0({ position: 384 })), spec)).toBe(true);
    expect(differsFromFit(buildPeakModel(with0({ limits: { ...rows[0].limits, amplitude: [0, null] } })), spec)).toBe(true);
    expect(differsFromFit(buildPeakModel(with0({ enabled: false })), spec)).toBe(true);
    expect(differsFromFit(buildPeakModel({ ...rigid, peakShape: "voigt" }), spec)).toBe(true);
    expect(differsFromFit(buildPeakModel({ ...rigid, useRigidConstraints: false }), spec)).toBe(true);
  });
});

describe("a fit and its table", () => {
  const rows = [
    makePeak({ position: 383, label: "E2g", limits: { position: [380, 386] } }),
    makePeak({ position: 395, enabled: false }),
    makePeak({ position: 408, label: "A1g" }),
  ];
  const fit = fitOf(state(rows), [[383.456, 5.1], [408.987, 6.2]]);
  const last = { ids: [rows[0].id, rows[2].id], fittedAt: fit.fit_context.fitted_at! };

  it("names each peak by its own row, whatever happened to the table since", () => {
    const edited = [rows[2], makePeak({ position: 100, label: "new" }), { ...rows[0], label: "E¹₂g" }];
    expect(fitPeakNames(fit, last, edited)).toEqual(["E¹₂g", "A1g"]);
    expect(fitPeakNames(fit, last, [rows[2]])).toEqual(["E2g", "A1g"]);
  });

  it("names each peak of a map by its own row too, unless that row was given to another peak", () => {
    const map = mapOf(state(rows), [383.456, 408.987], [rows[0].id, rows[2].id]);
    const renamed = rows.map((p, i) => ({ ...p, label: `band ${i}` }));
    expect(mapPeakNames(map, renamed)).toEqual(["band 0", "band 2"]);
    const more = [makePeak({ position: 100, label: "new" }), renamed[2], { ...renamed[0], position: 383.46, width: 5.1 }];
    expect(mapPeakNames(map, more)).toEqual(["band 0", "band 2"]);
    expect(mapPeakNames(map, [{ ...renamed[0], position: 300 }, renamed[2]])).toEqual(["E2g", "band 2"]);
    expect(mapPeakNames(map, [])).toEqual(["E2g", "A1g"]);
    expect(mapPeakNames({ ...map, spec: { ...map.spec, labels: [] }, rows: undefined }, renamed)).toEqual(["", ""]);      // made elsewhere
  });

  it("leaves a row alone that was given to another peak after the fit", () => {
    const table = [makePeak({ position: 1350, width: 30, label: "D" }), makePeak({ position: 1580, width: 15, label: "G" })];
    const own = fitOf(state(table), [[1349.2, 31], [1582.6, 16]]);
    const ids = table.map((row) => row.id);
    const made = { ids, fittedAt: own.fit_context.fitted_at! };
    const now = [{ ...table[0], position: 2690, label: "2D" }, table[1]];
    for (const one of [own, { ...own, fit_context: { ...own.fit_context, fitted_at: "of a map", rows: ids } }]) {
      expect(fitPeakNames(one, made, now)).toEqual(["D", "G"]);
      expect(adoptFit(one, made, now)).toEqual([now[0], { ...table[1], position: 1582.6, width: 16 }]);
      // None of its rows is left: the table is made from the fit, as when they were removed.
      const others = now.map((row, i) => ({ ...row, position: 2690 + 200 * i, label: "other" }));
      expect(adoptFit(one, made, others).map((p) => [p.position, p.label])).toEqual([[1349.2, "D"], [1582.6, "G"]]);
    }
    expect(mapPeakNames(mapOf(state(table), [1349.2, 1582.6]), now)).toEqual(["D", "G"]);
  });

  it.each([
    ["starts where its peak was found, far from where the fit began", 8, 1364.5, 1364.5],
    ["starts where the fit began, far from where its peak was found", 8, 1364.5, 1350],
    ["was moved by less than the width of its peak", 40, 1351.2, 1380],
  ])("knows a row that %s", (_, width, found, position) => {
    const table = [makePeak({ position: 1350, width, label: "D" })];
    const own = fitOf(state(table), [[found, 40]]);
    const now = [{ ...table[0], position, label: "defects" }];
    expect(fitPeakNames(own, { ids: [table[0].id], fittedAt: own.fit_context.fitted_at! }, now)).toEqual(["defects"]);
    expect(mapPeakNames(mapOf(state(table), [found]), now)).toEqual(["defects"]);
  });

  it("falls back to the names it was fitted with when the fit is not from this table", () => {
    expect(fitPeakNames(fit, { ids: [rows[2].id], fittedAt: "another fit" }, rows)).toEqual(["E2g", "A1g"]);
  });

  it("knows its rows also when a map made it", () => {
    const ofMap = { ...fit, fit_context: { ...fit.fit_context, fitted_at: "later", rows: last.ids } };
    const renamed = rows.map((row) => ({ ...row, label: `my ${row.label}` }));
    expect(fitPeakNames(ofMap, last, renamed)).toEqual(["my E2g", "my A1g"]);
    const next = adoptFit(ofMap, last, rows);
    expect(next.map((p) => [p.id, p.position])).toEqual([[rows[0].id, 383.46], [rows[1].id, 395], [rows[2].id, 408.99]]);
  });

  it("puts the fitted values in the rows they came from and touches nothing else", () => {
    const next = adoptFit(fit, last, rows);
    expect(next.map((p) => [p.position, p.width])).toEqual([[383.46, 5.1], [395, 10], [408.99, 6.2]]);
    expect(next[0]).toMatchObject({ id: rows[0].id, label: "E2g", limits: rows[0].limits });
    expect(next[1]).toBe(rows[1]);
  });

  it("makes a new table from a fit that has none", () => {
    const next = adoptFit(fit, { ids: [], fittedAt: null }, []);
    expect(next.map((p) => [p.position, p.label])).toEqual([[383.46, "E2g"], [408.99, "A1g"]]);
  });
});

it("writes the number of a peak in black or white, whichever can be read on its colour", () => {
  expect(["#f0e442", "#56b4e9", "#ffffff"].map(inkOn)).toEqual(["#000", "#000", "#000"]);      // yellow, light blue
  expect(["#0072b2", "#440154", "#000000"].map(inkOn)).toEqual(["#fff", "#fff", "#fff"]);
});

it("proposes the typical width of the table for a new peak", () => {
  expect(typicalWidth([])).toBe(10);
  expect(typicalWidth([5, 60, 7].map((width) => makePeak({ position: 1, width })))).toBe(7);
});

it("starts a clicked peak as wide as the band under the pointer", () => {
  const table = [makePeak({ position: 300, width: 8 })];
  // What the program finds in one spectrum of the film of the tester.
  const bands = [[408.8, 4.3], [420.6, 43], [456, 18], [521.5, 3.9]].map(([position, width]) => ({ position, width }));
  const width = (position: number, reach = 1) => widthAt(position, reach, bands, table);
  expect([width(409.5), width(422), width(458.8), width(521.6)]).toEqual([4.3, 43, 18, 3.9]);
  // Zoomed out, the pointer is less precise.
  expect([width(525, 1), width(525, 5)]).toEqual([8, 3.9]);
  expect(width(438)).toBe(8);
  expect(widthAt(520, 5, [], table)).toBe(8);
});
