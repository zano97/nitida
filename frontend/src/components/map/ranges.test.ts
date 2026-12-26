import { describe, expect, it } from "vitest";
import type { PlotlyJSON } from "@/types/api";
import { AUTOMATIC, completeRange, isInvalid, outliersOf, valueSpan, withSceneRanges, withTrace } from "./ranges";

const heatmap = (z: unknown): PlotlyJSON => ({ data: [{ type: "heatmap", z }], layout: {} });
/** An array the way Plotly's Python library writes it. */
const encoded = (values: number[]) => ({
  dtype: "f8",
  bdata: Buffer.from(new Float64Array(values).buffer).toString("base64"),
  shape: "2, 2",
});

describe("valueSpan", () => {
  it("reads both ways a figure can carry its values and skips the pixels without one", () => {
    expect(valueSpan(heatmap(encoded([383.5, Number.NaN, 381.25, 390])))).toEqual([381.25, 390]);
    expect(valueSpan(heatmap([[383.5, null], [381.25, 390]]))).toEqual([381.25, 390]);
  });

  it("is null when there is nothing to read", () => {
    expect(valueSpan(undefined)).toBeNull();
    expect(valueSpan(heatmap(encoded([Number.NaN, Number.NaN])))).toBeNull();
  });
});

describe("outliersOf", () => {
  const flake = Array.from({ length: 200 }, (_, i) => 384.7 + 0.3 * Math.sin(i));

  it("finds the few values that take up the colours of the others", () => {
    const { count, others } = outliersOf(heatmap(encoded([...flake, NaN, 394.6, 395, 381])))!;
    expect(count).toBe(3);
    expect(others[0]).toBeCloseTo(384.4, 3);
    expect(others[1]).toBeCloseTo(385, 3);
    expect(outliersOf(heatmap([[...flake, null], [394.6, null]]))?.count).toBe(1);
  });

  it("finds none in a map without them, with two phases, of one value or empty", () => {
    const phases = flake.map((value, i) => (i % 3 ? value : value + 12));
    for (const values of [flake, phases, [5, 5, 5, 5, 9], [NaN, NaN], []]) {
      expect(outliersOf(heatmap(encoded(values)))).toBeNull();
    }
    expect(outliersOf(undefined)).toBeNull();
  });
});

describe("completeRange", () => {
  it("fills the end that was left empty with the automatic value", () => {
    expect(completeRange([382, null], [380, 390])).toEqual([382, 390]);
    expect(completeRange([null, 388], [380, 390])).toEqual([380, 388]);
    expect(completeRange([0, 5], [380, 390])).toEqual([0, 5]);
  });

  it("asks for nothing when nothing was typed or the other end is not known yet", () => {
    expect(completeRange(AUTOMATIC, [380, 390])).toBeNull();
    expect(completeRange([382, null], null)).toBeNull();
  });

  it("refuses a minimum that is not below the maximum, typed or automatic", () => {
    for (const range of [[5, 1], [5, 5], [400, null], [null, 380]] as const) {
      expect(completeRange([...range], [380, 390])).toBeNull();
      expect(isInvalid([...range], [380, 390])).toBe(true);
    }
    expect(isInvalid(AUTOMATIC, [380, 390])).toBe(false);
    expect(isInvalid([400, null])).toBe(false);
  });
});

it("withTrace changes a copy", () => {
  const figure = heatmap([[1, 2]]);
  expect(withTrace(figure, { zmin: 1 }).data).toEqual([{ type: "heatmap", z: [[1, 2]], zmin: 1 }]);
  expect(figure.data).toEqual([{ type: "heatmap", z: [[1, 2]] }]);
});

it("withSceneRanges sets the typed axes and keeps the rest of the scene", () => {
  const scene = { camera: { eye: { x: 1 } }, xaxis: { title: "X" }, yaxis: { title: "Y" }, zaxis: { title: "Z" } };
  const figure: PlotlyJSON = { data: [], layout: { height: 720, scene } };
  expect(withSceneRanges(figure, { x: null, y: null, z: [380, 390] }).layout).toEqual({
    height: 720, scene: { ...scene, zaxis: { title: "Z", range: [380, 390] } },
  });
  expect(figure.layout.scene).toEqual(scene);
});
