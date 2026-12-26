// @vitest-environment jsdom
import { act } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";

// Stand-in for react-plotly.js: records what PlotlyChart hands to Plotly.
const plotCalls: any[] = [];
vi.mock("react-plotly.js", () => ({
  default: (props: any) => {
    plotCalls.push(props);
    return null;
  },
}));

const live = vi.hoisted(() => ({ fitToContainer: vi.fn(async () => {}), hideHoverLabel: vi.fn(async () => {}) }));
vi.mock("@/lib/plotlyExport", async (original) => ({ ...(await original<object>()), ...live }));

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

const looking = (x: number) => ({ eye: { x, y: 1, z: 1 } });

/** The live chart, seen from `x`. As in Plotly, its layout knows only what the page gave it: a turn or
 *  a zoom of a surface with the mouse goes into the layout of the FIRST figure. */
const drawn = (props: any, x: number) => Object.assign(document.createElement("div"), {
  layout: props.layout,
  data: props.data,
  _fullLayout: { width: 600, scene: { camera: looking(x + 0.1), _scene: { getCamera: () => looking(x) } } },
});

/** A surface: with a `uirevision` Plotly keeps what the user did to it. The page shows it from `x`. */
const turnedFrom = (x: number) => {
  const figure = fitFigure() as any;
  Object.assign(figure.layout, { uirevision: "fit", scene: { camera: { eye: { x, y: 1, z: 1 } } } });
  return figure as PlotlyJSON;
};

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
    // Any of them new, and Plotly reads the zoom in the layout as one the page has set: it would
    // not keep it on the next figure any more.
    expect(second.config).toBe(first.config);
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

  it("keeps a surface as the user turned it, until the page chooses another view", () => {
    const { rerender } = render(<PlotlyChart figure={turnedFrom(1)} height={680} />);
    const scene = () => last().layout.scene;
    const revisions = new Set();
    const next = (x: number) => {
      rerender(<PlotlyChart figure={turnedFrom(x)} height={680} />);
      revisions.add(scene().uirevision);
    };
    last().onInitialized(null, drawn(last(), -2));
    next(1);
    expect(scene().camera).toEqual(looking(-2));
    next(1); // before Plotly has drawn the last one
    expect(scene().camera).toEqual(looking(-2));
    last().onUpdate(null, drawn(last(), -3)); // turned again
    next(1);
    expect(scene().camera).toEqual(looking(-3));
    last().onUpdate(null, drawn(last(), -4));
    next(3);
    expect(scene().camera).toEqual(looking(3));
    next(3); // the view chosen is not on screen yet
    expect(scene().camera).toEqual(looking(3));
    // With the same revision twice, Plotly mixes a camera of its own into the one it is given.
    expect(revisions.size).toBe(5);
    expect(revisions.has(undefined)).toBe(false);
  });

  it("has Plotly draw the view on screen again after a resize or another tool", () => {
    vi.useFakeTimers();
    try {
      render(<PlotlyChart figure={fitFigure()} />);
      let x = 3;
      const gd = drawn(last(), x);
      gd._fullLayout.scene._scene.getCamera = () => looking(x);
      last().onUpdate(null, gd);
      expect(gd.layout.scene.camera).toEqual(looking(3));
      last().onUpdate(null, gd);          // Plotly tells a step of the wheel before it makes it
      x = 4;
      vi.runAllTimers();
      expect(gd.layout.scene.camera).toEqual(looking(4));
      last().onUpdate(null, gd);          // the page was left at once: Plotly has taken everything away
      Object.assign(gd, { layout: undefined, _fullLayout: undefined });
      expect(() => vi.runAllTimers()).not.toThrow();
    } finally {
      vi.useRealTimers();
    }
  });

  it("leaves zoom and legend to Plotly on a figure with a uirevision", async () => {
    render(<PlotlyChart figure={turnedFrom(1)} height={680} />);
    simulateZoomAndLegendClick(last());
    await act(async () => {
      document.documentElement.setAttribute("data-theme", "light");
      await new Promise((r) => setTimeout(r, 0));
    });
    expect(last().layout).toMatchObject({ uirevision: "fit", scene: { camera: { eye: { x: -2 } } } });
    expect(last().layout.xaxis2.range).toBeUndefined();
    expect(last().data[1].visible).toBeUndefined();
  });

  it("is drawn again when its place changes, not when it is first drawn", () => {
    let resized = () => {};
    vi.stubGlobal("ResizeObserver", class {
      constructor(callback: () => void) { resized = callback; }
      observe() {}
      disconnect() {}
    });
    const gd = document.createElement("div");
    render(<PlotlyChart figure={fitFigure()} />);
    last().onInitialized(null, gd);
    resized();
    expect(live.fitToContainer).not.toHaveBeenCalled();
    resized();
    expect(live.fitToContainer.mock.calls).toEqual([[gd]]);
    vi.unstubAllGlobals();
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
    expect(withViewState(figure, drawn(props, 7)).layout).toMatchObject({ scene: { camera: looking(7) } });
    // the themed display layout does not leak into the export
    expect(layout.paper_bgcolor).toBeUndefined();
    expect(layout.height).toBeUndefined();
  });
});

describe("PlotlyChart — full screen", () => {
  it("opens on the view of the page, fills the window and closes with Escape", () => {
    const { rerender } = render(<PlotlyChart figure={fitFigure()} height={680} />);
    const page = last();
    simulateZoomAndLegendClick(page);
    fireEvent.click(screen.getByLabelText("Open chart fullscreen"));
    const { layout, data } = last();
    expect(layout).not.toBe(page.layout);
    expect(layout).toMatchObject({ xaxis2: { range: [1300, 1400] }, yaxis: { range: [100, 500] }, scene: { camera: { eye: { x: -2 } } } });
    expect(layout.height).toBeUndefined();
    expect(data[1].visible).toBe("legendonly");
    // A pixel refitted from there brings a new figure: what is shown stays.
    rerender(<PlotlyChart figure={fitFigure()} height={680} />);
    const next = plotCalls.slice(-2).find((props) => props.layout.height === undefined);
    expect(next.layout).not.toBe(layout);
    expect(next.layout).toMatchObject({ xaxis2: { range: [1300, 1400] }, scene: { camera: { eye: { x: -2 } } } });
    expect(next.data[1].visible).toBe("legendonly");
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
    // A surface opens as it is on screen.
    const shown = plotCalls.filter((props) => props.layout.height === 680).pop();
    shown.onUpdate(null, drawn(shown, 5));
    fireEvent.click(screen.getByLabelText("Open chart fullscreen"));
    expect(last().layout.height).toBeUndefined();
    expect(last().layout.scene.camera).toEqual(looking(5));
    const gd = drawn(last(), 6); // turned there
    last().onUpdate(null, gd);
    expect(gd.layout.scene.camera).toEqual(looking(6));
  });

  it("keeps a surface as it was turned there when the next figure comes, and the page as it was", async () => {
    const { rerender } = render(<PlotlyChart figure={turnedFrom(1)} height={680} />);
    const shown = (full: boolean) => plotCalls.filter((props) => (props.layout.height === undefined) === full).pop();
    const turn = (full: boolean, x: number) => shown(full).onUpdate(null, drawn(shown(full), x));
    const camera = (full: boolean) => shown(full).layout.scene.camera;
    turn(false, 2);
    fireEvent.click(screen.getByLabelText("Open chart fullscreen"));
    expect(camera(true)).toEqual(looking(2));
    turn(true, 3);
    rerender(<PlotlyChart figure={turnedFrom(1)} height={680} />);          // the map that was running is ready
    expect([camera(true), camera(false)]).toEqual([looking(3), looking(2)]);
    turn(true, 4);
    await act(async () => {
      document.documentElement.setAttribute("data-theme", "dusk");
      await new Promise((r) => setTimeout(r, 0));
    });
    expect([camera(true), camera(false)]).toEqual([looking(4), looking(2)]);
    fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" });
    fireEvent.click(screen.getByLabelText("Open chart fullscreen"));
    expect(camera(true)).toEqual(looking(2));
  });
});

describe("PlotlyChart — the wheel over a 3D figure", () => {
  /** What Plotly draws a 3D figure in. It takes every turn of the wheel that gets there. */
  const surfaceIn = (place: Element) => {
    const canvas = document.createElement("canvas");
    place.appendChild(document.createElement("div")).className = "gl-container";
    place.lastElementChild!.append(canvas);
    const taken = vi.fn();
    canvas.addEventListener("wheel", taken);
    return { canvas, turn: (keys = {}) => fireEvent.wheel(canvas, { deltaY: 100, ...keys }), taken };
  };

  it("scrolls the page; with Ctrl or Cmd it zooms, and in full screen", () => {
    const { container } = render(<PlotlyChart figure={fitFigure()} height={300} />);
    const page = surfaceIn(container.firstElementChild!);
    page.turn();
    expect(page.taken).not.toHaveBeenCalled();
    page.turn({ ctrlKey: true });
    page.turn({ metaKey: true });
    expect(page.taken).toHaveBeenCalledTimes(2);

    fireEvent.click(screen.getByLabelText("Open chart fullscreen"));
    const full = surfaceIn(screen.getByRole("dialog"));
    full.turn();
    expect(full.taken).toHaveBeenCalledTimes(1);
  });

  it("moves the figure under a mouse at rest: Plotly is told where it is now, or a press would turn the surface", () => {
    const { container } = render(<PlotlyChart figure={fitFigure()} height={300} />);
    fireEvent.click(screen.getByLabelText("Open chart fullscreen")); // there it may be drawn under the mouse
    // jsdom takes no window in an event: here it gets it afterwards.
    const Plain = MouseEvent;
    vi.stubGlobal("MouseEvent", class {
      constructor(type: string, { view, ...init }: MouseEventInit) {
        return Object.defineProperty(new Plain(type, init), "view", { value: view });
      }
    });
    const told: unknown[] = [];
    // Without its window WebKit (Mac, Linux) leaves out how far the page has scrolled, and the surface turns over.
    const tell = (e: MouseEvent) => told.push([e.type, e.buttons, e.clientX, e.clientY, e.view === window]);
    for (const place of [container.firstElementChild!, screen.getByRole("dialog")]) {
      const { canvas } = surfaceIn(place);
      canvas.addEventListener("mousemove", tell);
      canvas.addEventListener("mousedown", tell);
      fireEvent(canvas, new MouseEvent("mousedown", { bubbles: true, buttons: 1, clientX: 30, clientY: 40, view: window }));
    }
    vi.unstubAllGlobals();
    const [move, press] = [["mousemove", 0, 30, 40, true], ["mousedown", 1, 30, 40, true]];
    expect(told).toEqual([move, press, move, press]);
  });

  it("leaves the wheel to Plotly beside it: a long legend is scrolled with it", () => {
    const { container } = render(<PlotlyChart figure={fitFigure()} height={300} />);
    const legend = container.firstElementChild!.appendChild(document.createElement("div"));
    const taken = vi.fn();
    legend.addEventListener("wheel", taken);
    fireEvent.wheel(legend, { deltaY: 100 });
    expect(taken).toHaveBeenCalledTimes(1);
  });
});

describe("PlotlyChart — clicks", () => {
  /** A graph div whose plot area is 100 x 100 px at (90, 20) and shows x 0..1000, y 0..10. Plotly
   *  has widened the left margin, 60 px in the layout, to fit the numbers of the axis. */
  function graphDiv() {
    const gd = document.createElement("div") as any;
    gd._fullLayout = {
      width: 200, height: 200, margin: { l: 60, r: 10, t: 20, b: 80 },
      xaxis: { _offset: 90, _length: 100, p2c: (px: number) => px * 10 },
      yaxis: { _offset: 20, _length: 100, p2c: (py: number) => 10 - py / 10 },
    };
    return gd;
  }
  const click = (gd: HTMLElement, detail = 1, clientX = 128) =>
    gd.dispatchEvent(new MouseEvent("click", { clientX, clientY: 70, detail }));

  it("reports a click on the empty plot area to the callback of the last render only", () => {
    const [first, second, gd] = [vi.fn(), vi.fn(), graphDiv()];
    const figure = fitFigure();
    const { rerender } = render(<PlotlyChart figure={figure} onPointClick={first} />);
    plotCalls[0].onInitialized(null, gd);
    click(gd);
    click(gd, 1, 80); // on the numbers of the axis
    expect(first.mock.calls).toEqual([[{ x: 380, y: 5, reach: 40 }]]);

    rerender(<PlotlyChart figure={figure} onPointClick={second} />);
    last().onUpdate(null, gd);
    click(gd);
    expect([first.mock.calls.length, second.mock.calls.length]).toEqual([1, 1]);

    rerender(<PlotlyChart figure={figure} />);
    last().onUpdate(null, gd);
    click(gd);
    expect([first.mock.calls.length, second.mock.calls.length]).toEqual([1, 1]);
  });

  it("takes a double click (reset the zoom) as one click, on a data point too", () => {
    const [onClick, gd] = [vi.fn(), graphDiv()];
    render(<PlotlyChart figure={fitFigure()} onPointClick={onClick} />);
    plotCalls[0].onInitialized(null, gd);
    click(gd, 1);
    click(gd, 2);
    expect(onClick).toHaveBeenCalledTimes(1);
    last().onClick({ points: [{ x: 1, y: 4 }], event: { detail: 1 } });
    last().onClick({ points: [{ x: 1, y: 4 }], event: { detail: 2 } });
    expect(onClick).toHaveBeenCalledTimes(2);
    expect(live.hideHoverLabel.mock.calls).toEqual([[gd]]);
  });

  it("gives a position picker the place of the mouse, not the point Plotly last hovered", () => {
    const [onCursor, gd] = [vi.fn(), graphDiv()];
    render(<PlotlyChart figure={fitFigure()} onCursorClick={onCursor} />);
    plotCalls[0].onInitialized(null, gd);
    last().onClick?.({ points: [{ x: 1, y: 4 }], event: { detail: 1 } });
    click(gd, 1);
    click(gd, 2);
    expect(onCursor.mock.calls).toEqual([[{ x: 380, y: 5, reach: 40 }]]);
  });

  it("answers in full screen as on the page, one click at a time", () => {
    const [onPoint, onCursor] = [vi.fn(), vi.fn()];
    const { rerender } = render(<PlotlyChart figure={fitFigure()} onPointClick={onPoint} />);
    fireEvent.click(screen.getByLabelText("Open chart fullscreen"));
    const gd = graphDiv();
    last().onInitialized(null, gd);
    // Plotly tells of a point first, then the page of the browser of the same click.
    last().onClick({ points: [{ x: 1, y: 4, data: { name: "map" } }], event: { detail: 1 } });
    click(gd);
    expect(onPoint.mock.calls).toEqual([[expect.objectContaining({ x: 1, y: 4, traceName: "map" })]]);
    rerender(<PlotlyChart figure={fitFigure()} onCursorClick={onCursor} />);
    click(gd);
    expect(onCursor.mock.calls).toEqual([[{ x: 380, y: 5, reach: 40 }]]);
  });

  it("has no selection tools: they only leave dashed shapes on the plot", () => {
    render(<PlotlyChart figure={fitFigure()} />);
    expect(last().config.modeBarButtonsToRemove).toEqual(expect.arrayContaining(["lasso2d", "select2d", "toImage"]));
  });
});
