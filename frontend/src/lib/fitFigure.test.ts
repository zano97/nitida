import { describe, expect, it } from "vitest";
import {
  finalFitFigure, fitLegend, styledFitFigure, withoutHidden, withStartCurves, workingFitFigure,
} from "./fitFigure";
import type { PlotlyJSON } from "@/types/api";
import { DEFAULT_FONTS } from "@/types/api";

const figure = {
  data: [
    { name: "SNIP Background", meta: { role: "background" }, line: { color: "gray" } },
    { name: "Peak 1", meta: { role: "floor", peak: 1 } },
    { name: "Peak 1", meta: { role: "peak", peak: 1, top: [383, 900] }, line: { width: 2.5, color: "x" } },
    { name: "Peak 2", meta: { role: "peak", peak: 2, top: [408, 700] }, line: { width: 2.5 } },
    { name: "Experimental Data", meta: { role: "data" }, marker: { size: 4, color: "black" } },
    { name: "Total Fit", meta: { role: "fit" }, line: { width: 3.5 } },
  ],
  layout: {
    title: { text: "T", font: { family: "Arial" } },
    xaxis: { tickfont: {} },
    xaxis2: { title: { text: "Raman shift", font: { family: "Arial" } } },
    legend: { x: 1.02 },
  },
} as unknown as PlotlyJSON;

const style = {
  fonts: { ...DEFAULT_FONTS, axes: 21 },
  colors: { data: "#111111", fit: "#222222" },
  legends: { data: "Dots", fit: "", background: "" },
  peakNames: ["E2g", ""],
  peakColors: ["", "#ff0000"],
  fillOpacity: 0.5,
};

describe("the fit figure with the user's style", () => {
  it("names and colours each trace by its role", () => {
    const before = structuredClone(figure);
    const { data, layout } = styledFitFigure(figure, style) as any;
    expect(data.map((t: any) => t.name)).toEqual([
      "SNIP Background", "Peak 1", "E2g", "Peak 2", "Dots", "Total Fit",
    ]);
    expect(data[2]).toMatchObject({ line: { width: 2.5, color: "#0072b2" }, fillcolor: "rgba(0, 114, 178, 0.5)" });
    expect(data[3]).toMatchObject({ line: { color: "#ff0000" }, fillcolor: "rgba(255, 0, 0, 0.5)" });
    expect(data[4].marker).toEqual({ size: 4, color: "#111111" });
    expect(layout.xaxis2.title).toEqual({ text: "Raman shift", font: { family: "Arial", size: 21 } });
    expect(layout.legend).toMatchObject({ x: 1.02, font: { size: DEFAULT_FONTS.legend } });
    // The figure is the one in the query cache.
    expect(figure).toEqual(before);
  });

  it("uses the user's name for the background", () => {
    for (const name of ["Substrate", "Background"]) {
      const { data } = styledFitFigure(figure, { ...style, legends: { ...style.legends, background: name } }) as any;
      expect(data[0].name).toBe(name);
    }
  });
});

describe("the legend under the chart", () => {
  const styled = styledFitFigure(figure, style);

  it("lists what the figure shows, each with its colour", () => {
    expect(fitLegend(styled).map(({ key, name, color }) => [key, name, color])).toEqual([
      ["data", "Dots", "#111111"], ["fit", "Total Fit", "#222222"], ["background", "SNIP Background", "gray"],
      ["peak-1", "E2g", "#0072b2"], ["peak-2", "Peak 2", "#ff0000"],
    ]);
  });

  it("a hidden peak leaves the chart, its number and the saved figure", () => {
    const left = withoutHidden(styled, new Set(["peak-1"]));
    expect((left.data as any[]).map((t) => t.name)).toEqual(["SNIP Background", "Peak 2", "Dots", "Total Fit"]);
    expect((workingFitFigure(left).data as any[])[4]).toMatchObject({ x: [408], y: [700], text: ["2"] });
    expect((finalFitFigure(left).layout as any).legend.x).toBe(1.02);
  });
});

describe("the curves a fit starts from", () => {
  const preview = {
    raman_shift: [1, 2, 3], total: [1, 6, 2], components: [[0, 5, 0], [0, 0, 1]], baseline: 1, background: [10, 10, 10],
  };
  const curves = [
    { component: 0, number: 1, position: 2, color: "#0072b2" },
    { component: 1, number: 3, position: 3, color: "#e69f00", emphasis: true },
  ];

  it("draws one per peak, the sum, and a number above it at each peak", () => {
    const { data } = withStartCurves(figure, preview, curves, { total: true, original: false }) as any;
    const [first, second, total, names] = data.slice(figure.data.length);
    expect([first.y, second.y, total.y]).toEqual([[1, 6, 1], [1, 1, 2], [1, 6, 2]]);
    expect(names).toMatchObject({ x: [2, 3], y: [6, 2], text: ["1", "<b>3</b>"] });
  });

  it("puts the subtracted background back under them on the original data", () => {
    const { data } = withStartCurves(figure, preview, [curves[0]], { total: false, original: true }) as any;
    const [curve, names] = data.slice(figure.data.length);
    expect(curve.y).toEqual([11, 16, 11]);
    expect(names.y).toEqual([16]);
  });
});
