// @vitest-environment jsdom
import { act } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render } from "@testing-library/react";

// Stand-in for react-plotly.js: records what PlotlyChart hands to Plotly.
const plotCalls: Array<{ data: any[]; layout: any; config: any; revision: number }> = [];
vi.mock("react-plotly.js", () => ({
  default: (props: any) => {
    plotCalls.push(props);
    return null;
  },
}));

import { PlotlyChart } from "./PlotlyChart";
import { withViewState } from "@/lib/plotlyExport";
import type { PlotlyJSON } from "@/types/api";

/** The Fit page figure with the residual strip (2-row shared-x subplot). */
const fitFigure = (): PlotlyJSON =>
  ({
    data: [
      { type: "scatter", name: "Experimental Data", x: [1, 2, 3], y: [4, 5, 6] },
      { type: "scatter", name: "Residuals", x: [1, 2, 3], y: [0, 1, -1], xaxis: "x2", yaxis: "y2" },
    ],
    layout: {
      xaxis: { matches: "x2", showticklabels: false },
      yaxis: { title: { text: "Intensity" } },
      xaxis2: { title: { text: "Raman shift" } },
      yaxis2: { title: { text: "Residual" } },
      scene: { camera: { eye: { x: 1, y: 1, z: 1 } } },
    },
  }) as unknown as PlotlyJSON;

const last = () => plotCalls[plotCalls.length - 1];

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

/** What Plotly does to the objects it was given when the user box-zooms / clicks the legend. */
function simulateZoomAndLegendClick(props: { data: any[]; layout: any }) {
  for (const [axis, range] of [
    ["xaxis", [1300, 1400]],
    ["yaxis", [100, 500]],
    ["xaxis2", [1300, 1400]],
    ["yaxis2", [-3, 3]],
  ] as const) {
    props.layout[axis].range = [...range];
    props.layout[axis].autorange = false;
  }
  props.layout.scene.camera.eye.x = -2;
  props.data[1].visible = "legendonly";
}

beforeEach(() => {
  cleanup();
  plotCalls.length = 0;
});

describe("PlotlyChart — Plotly never gets the caller's figure", () => {
  it("hands Plotly deep copies, so a zoom cannot half-mutate the page's figure", () => {
    const figure = fitFigure();
    const snapshot = JSON.parse(JSON.stringify(figure));
    render(<PlotlyChart figure={figure} height={680} />);

    const props = last();
    const layout = figure.layout as any;
    for (const key of ["xaxis", "yaxis", "xaxis2", "yaxis2", "scene"]) {
      expect(props.layout[key]).not.toBe(layout[key]);
    }
    expect(props.layout.scene.camera).not.toBe(layout.scene.camera);
    expect(props.data[0]).not.toBe((figure.data as any[])[0]);
    // the numeric arrays are shared, not duplicated
    expect(props.data[0].y).toBe((figure.data as any[])[0].y);
    expect(props.layout.height).toBe(680);
    expect(props.layout.xaxis2.title).toEqual({ text: "Raman shift" });

    simulateZoomAndLegendClick(props);
    expect(figure).toEqual(snapshot);
  });

  it("keeps the SAME objects across re-renders, so the on-screen zoom persists", () => {
    const figure = fitFigure();
    const { rerender } = render(<PlotlyChart figure={figure} height={680} />);
    const first = last();
    simulateZoomAndLegendClick(first);

    rerender(<PlotlyChart figure={figure} height={680} className="other" />);
    const second = last();
    expect(second).not.toBe(first); // it did re-render
    expect(second.layout).toBe(first.layout);
    expect(second.data).toBe(first.data);
    expect(second.revision).toBe(first.revision);
    expect(second.layout.yaxis.range).toEqual([100, 500]);
    expect(second.data[1].visible).toBe("legendonly");
  });

  it("starts from fresh copies (and a new datarevision) for a new figure", () => {
    const { rerender } = render(<PlotlyChart figure={fitFigure()} height={680} />);
    const first = last();
    simulateZoomAndLegendClick(first);

    rerender(<PlotlyChart figure={fitFigure()} height={680} />);
    const second = last();
    expect(second.layout).not.toBe(first.layout);
    expect(second.layout.xaxis2.range).toBeUndefined();
    expect(second.data[1].visible).toBeUndefined();
    expect(second.layout.datarevision).toBeGreaterThan(first.layout.datarevision);
    expect(second.revision).toBe(second.layout.datarevision);
  });

  it("rebuilds the themed layout on a theme flip but keeps the user's view", async () => {
    const figure = fitFigure();
    render(<PlotlyChart figure={figure} height={680} />);
    const first = last();
    simulateZoomAndLegendClick(first);

    await act(async () => {
      document.documentElement.setAttribute("data-theme", "dark");
      await new Promise((r) => setTimeout(r, 0)); // MutationObserver is async
    });
    const second = last();
    expect(second.layout).not.toBe(first.layout);
    expect(second.layout.xaxis2).toMatchObject({ autorange: false, range: [1300, 1400] });
    expect(second.layout.yaxis).toMatchObject({ autorange: false, range: [100, 500] });
    expect(second.layout.scene.camera.eye.x).toBe(-2);
    expect(second.data[1].visible).toBe("legendonly"); // legend state too
    expect(second.layout.datarevision).toBe(first.layout.datarevision);
    expect(figure).toEqual(fitFigure());
  });

  it("export reads the live view: every axis, the camera and the legend state (WYSIWYG)", () => {
    const figure = fitFigure();
    const graphDivRef = { current: null as any };
    render(<PlotlyChart figure={figure} height={680} graphDivRef={graphDivRef} />);
    const props = last();

    // not zoomed → the export is the full figure
    expect(withViewState(figure, { layout: props.layout, data: props.data })).toBe(figure);

    simulateZoomAndLegendClick(props);
    const out = withViewState(figure, { layout: props.layout, data: props.data });
    const layout = out.layout as any;
    expect(layout.xaxis).toMatchObject({ autorange: false, range: [1300, 1400] });
    expect(layout.yaxis).toMatchObject({ autorange: false, range: [100, 500] });
    expect(layout.xaxis2).toMatchObject({ autorange: false, range: [1300, 1400] });
    expect(layout.yaxis2).toMatchObject({ autorange: false, range: [-3, 3] });
    expect(layout.scene.camera.eye.x).toBe(-2);
    expect((out.data as any[])[1].visible).toBe("legendonly");
    // the themed display layout does not leak into the export
    expect(layout.paper_bgcolor).toBeUndefined();
    expect(layout.height).toBeUndefined();
  });
});
