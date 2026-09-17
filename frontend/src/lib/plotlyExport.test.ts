// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from "vitest";

const toImage = vi.fn();
vi.mock("plotly.js/dist/plotly", () => ({ default: { toImage: (...a: unknown[]) => toImage(...a) } }));

import {
  EXPORT_PRESETS,
  MAX_RASTER_PIXELS,
  base64ToBytes,
  clampScale,
  copyViewState,
  figureToBlob,
  isFullyTransparent,
  stripDisplayOnlyLayout,
  withTraceVisibility,
  withViewState,
} from "./plotlyExport";

// 1×1 transparent PNG
const PNG_B64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
const PNG_MAGIC = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

async function bytesOf(blob: Blob): Promise<number[]> {
  const buf = await new Promise<ArrayBuffer>((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result as ArrayBuffer);
    r.onerror = () => reject(r.error);
    r.readAsArrayBuffer(blob);
  });
  return Array.from(new Uint8Array(buf));
}

const figure = () => ({
  data: [{ type: "scatter", x: [1, 2, 3], y: [4, 5, 6], name: "Total Fit" }],
  layout: {
    title: { text: "Fit" },
    autosize: true,
    datarevision: 7,
    width: 640,
    height: 560,
    yaxis2: { range: [-1, 1] },
  },
  config: { displaylogo: false },
});

beforeEach(() => {
  toImage.mockReset();
  toImage.mockImplementation(async (_fig: unknown, o: { format: string }) =>
    o.format === "svg" ? "<svg xmlns='http://www.w3.org/2000/svg'></svg>" : PNG_B64,
  );
});

describe("clampScale", () => {
  it("keeps the requested scale when the canvas fits the budget", () => {
    expect(clampScale(1200, 800, 2)).toBe(2);
    expect(clampScale(1600, 1200, 2)).toBe(2);
  });
  it("shrinks oversized canvases but never below 1", () => {
    expect(clampScale(4000, 4000, 2)).toBe(1);
    const s = clampScale(3000, 2000, 4);
    expect(s).toBeLessThan(4);
    expect(3000 * 2000 * s * s).toBeLessThanOrEqual(MAX_RASTER_PIXELS + 1);
  });
});

describe("base64ToBytes", () => {
  it("decodes without fetch(data:) and ignores whitespace", () => {
    expect(Array.from(base64ToBytes(PNG_B64)).slice(0, 8)).toEqual(PNG_MAGIC);
    expect(Array.from(base64ToBytes("AQID\n BAU="))).toEqual([1, 2, 3, 4, 5]);
  });
});

describe("stripDisplayOnlyLayout", () => {
  it("drops display-only keys on a copy", () => {
    const layout = figure().layout;
    const out = stripDisplayOnlyLayout(layout);
    expect(out).toEqual({ title: { text: "Fit" }, yaxis2: { range: [-1, 1] } });
    expect(layout.autosize).toBe(true); // input untouched
    expect(stripDisplayOnlyLayout(undefined)).toEqual({});
  });
});

describe("figureToBlob", () => {
  it("renders a PNG blob from the raw base64 payload", async () => {
    const blob = await figureToBlob(figure(), "png", EXPORT_PRESETS.fitWithResiduals);
    expect(blob.type).toBe("image/png");
    expect((await bytesOf(blob)).slice(0, 8)).toEqual(PNG_MAGIC);

    expect(toImage).toHaveBeenCalledTimes(1);
    const [fig, opts] = toImage.mock.calls[0];
    expect(opts).toEqual({
      format: "png", width: 1200, height: 900, scale: 2,
      imageDataOnly: true, setBackground: "opaque",
    });
    expect(fig.layout).toEqual({ title: { text: "Fit" }, yaxis2: { range: [-1, 1] } });
    expect(fig.config).toMatchObject({ displaylogo: false, staticPlot: true, responsive: false });
  });

  it("also accepts a full data URL", async () => {
    toImage.mockResolvedValue(`data:image/png;base64,${PNG_B64}`);
    const blob = await figureToBlob(figure(), "png");
    expect((await bytesOf(blob)).slice(0, 8)).toEqual(PNG_MAGIC);
  });

  it("never mutates or shares the caller's figure", async () => {
    const fig = figure();
    const snapshot = JSON.parse(JSON.stringify(fig));
    await figureToBlob(fig, "png");
    expect(fig).toEqual(snapshot);
    const passed = toImage.mock.calls[0][0];
    expect(passed.data).not.toBe(fig.data);
    expect(passed.data[0]).not.toBe(fig.data[0]);
  });

  it("falls back to the layout size, then to 1200×800", async () => {
    await figureToBlob(figure(), "png");
    expect(toImage.mock.calls[0][1]).toMatchObject({ width: 640, height: 560 });
    await figureToBlob({ data: [], layout: {} }, "png");
    expect(toImage.mock.calls[1][1]).toMatchObject({ width: 1200, height: 800 });
  });

  it("clamps the scale of oversized rasters", async () => {
    await figureToBlob(figure(), "png", { width: 4000, height: 4000, scale: 3 });
    expect(toImage.mock.calls[0][1].scale).toBe(1);
  });

  it("returns SVG markup with scale 1", async () => {
    const blob = await figureToBlob(figure(), "svg", EXPORT_PRESETS.fit);
    expect(blob.type).toBe("image/svg+xml");
    expect(blob.size).toBeGreaterThan(10);
    expect(toImage.mock.calls[0][1]).toMatchObject({ format: "svg", scale: 1, width: 1200, height: 800 });
  });

  it("rejects with a readable error when the webview returns an empty image", async () => {
    toImage.mockResolvedValue("data:,");
    await expect(figureToBlob(figure(), "png")).rejects.toThrow(/empty/i);
    toImage.mockResolvedValue("");
    await expect(figureToBlob(figure(), "svg")).rejects.toThrow(/SVG/);
  });
});

describe("withViewState", () => {
  const raw = () => ({
    data: [{ type: "surface", z: [[1, 2], [3, 4]] }],
    layout: {
      paper_bgcolor: "white",
      font: { family: "Arial" },
      scene: { camera: { eye: { x: 1.5, y: 1.5, z: 1.2 } }, aspectmode: "manual" },
      xaxis: { title: { text: "X" } },
      yaxis: { title: { text: "Y" }, range: [0, 10] },
    } as Record<string, unknown>,
  });

  it("is a no-op without a live graph div", () => {
    const fig = raw();
    expect(withViewState(fig, null)).toBe(fig);
    expect(withViewState(fig, {})).toBe(fig);
    expect(withViewState(fig, { layout: { xaxis: { autorange: true, range: [1, 2] } } })).toBe(fig);
  });

  it("carries the mouse-rotated 3D camera but none of the themed display layout", () => {
    const fig = raw();
    const snapshot = JSON.parse(JSON.stringify(fig));
    const camera = { eye: { x: -0.4, y: 2.1, z: 0.3 }, up: { x: 0, y: 0, z: 1 } };
    const out = withViewState(fig, {
      layout: {
        paper_bgcolor: "transparent",
        font: { family: "IBM Plex Mono", color: "#eee" },
        scene: { camera, bgcolor: "black" },
      },
    });
    const layout = out.layout as any;
    expect(layout.scene.camera).toEqual(camera);
    expect(layout.scene.camera).not.toBe(camera); // a copy
    expect(layout.scene.aspectmode).toBe("manual"); // raw scene keys kept
    expect(layout.scene.bgcolor).toBeUndefined(); // display-only keys not copied
    expect(layout.paper_bgcolor).toBe("white");
    expect(layout.font).toEqual({ family: "Arial" });
    expect(fig).toEqual(snapshot); // caller's figure untouched
  });

  it("carries zoomed 2D axis ranges only", () => {
    const out = withViewState(raw(), {
      layout: {
        xaxis: { autorange: false, range: [2, 5], gridcolor: "#333" },
        // Plotly back-fills range + autorange:true on every auto-ranged axis.
        yaxis2: { autorange: true, range: [0, 99] },
        xaxis2: { autorange: false, range: [7, 8] },
      },
    });
    const layout = out.layout as any;
    expect(layout.xaxis).toEqual({ title: { text: "X" }, autorange: false, range: [2, 5] });
    expect(layout.yaxis).toEqual({ title: { text: "Y" }, range: [0, 10] }); // not on screen → raw
    expect(layout.yaxis2).toBeUndefined(); // auto-ranged and untouched → nothing to carry
    expect(layout.xaxis2).toEqual({ autorange: false, range: [7, 8] });
  });
});

// The Fit page figure with the residual strip: a 2-row shared-x subplot.
describe("view state of a multi-axis (fit + residuals) figure", () => {
  const fitFigure = () => ({
    data: [
      { type: "scatter", name: "Experimental Data", x: [1, 2, 3], y: [4, 5, 6] },
      { type: "scatter", name: "Total Fit", x: [1, 2, 3], y: [4, 5, 6] },
      { type: "scatter", name: "Residuals", x: [1, 2, 3], y: [0, 0.1, -0.1], xaxis: "x2", yaxis: "y2" },
    ],
    layout: {
      paper_bgcolor: "white",
      xaxis: { matches: "x2", showticklabels: false, domain: [0, 1] },
      yaxis: { title: { text: "Intensity" }, domain: [0.3, 1] },
      xaxis2: { title: { text: "Raman shift" }, domain: [0, 1] },
      yaxis2: { title: { text: "Residual" }, domain: [0, 0.22] },
    } as Record<string, unknown>,
  });

  /** gd.layout after a box zoom on the top panel: Plotly sets ALL FOUR axes. */
  const zoomedLive = () => ({
    paper_bgcolor: "transparent",
    font: { color: "#eee" },
    xaxis: { matches: "x2", autorange: false, range: [1300, 1400], gridcolor: "#333" },
    yaxis: { autorange: false, range: [120, 480], gridcolor: "#333" },
    xaxis2: { autorange: false, range: [1300, 1400], gridcolor: "#333" },
    yaxis2: { autorange: true, range: [-12.5, 11.8] },
  });

  it("copies range/autorange of EVERY zoomed axis, so x and y stay coherent", () => {
    const fig = fitFigure();
    const snapshot = JSON.parse(JSON.stringify(fig));
    const live = zoomedLive();
    const liveSnapshot = JSON.parse(JSON.stringify(live));

    const layout = withViewState(fig, { layout: live }).layout as any;

    expect(layout.xaxis).toEqual({ matches: "x2", showticklabels: false, domain: [0, 1], autorange: false, range: [1300, 1400] });
    expect(layout.yaxis).toEqual({ title: { text: "Intensity" }, domain: [0.3, 1], autorange: false, range: [120, 480] });
    expect(layout.xaxis2).toEqual({ title: { text: "Raman shift" }, domain: [0, 1], autorange: false, range: [1300, 1400] });
    // the residual axis was not zoomed → stays automatic
    expect(layout.yaxis2).toEqual({ title: { text: "Residual" }, domain: [0, 0.22] });
    // themed display keys never leak
    expect(layout.paper_bgcolor).toBe("white");
    expect(layout.font).toBeUndefined();
    expect(layout.xaxis.gridcolor).toBeUndefined();
    // copies, and nobody's input was touched
    expect(layout.yaxis.range).not.toBe(live.yaxis.range);
    expect(fig).toEqual(snapshot);
    expect(live).toEqual(liveSnapshot);
  });

  it("also carries a zoom made on the residual strip only", () => {
    const layout = withViewState(fitFigure(), {
      layout: {
        xaxis: { autorange: true, range: [100, 3200] },
        yaxis: { autorange: true, range: [0, 900] },
        xaxis2: { autorange: true, range: [100, 3200] },
        yaxis2: { autorange: false, range: [-3, 3] },
      },
    }).layout as any;
    expect(layout.yaxis2).toEqual({ title: { text: "Residual" }, domain: [0, 0.22], autorange: false, range: [-3, 3] });
    expect(layout.yaxis.range).toBeUndefined();
    expect(layout.xaxis.autorange).toBeUndefined();
  });

  it("returns the figure itself when the user has not zoomed (export = full figure)", () => {
    const fig = fitFigure();
    const untouched = {
      layout: {
        xaxis: { autorange: true, range: [100, 3200] },
        yaxis: { autorange: true, range: [0, 900] },
        xaxis2: { autorange: true, range: [100, 3200] },
        yaxis2: { autorange: true, range: [-12, 12] },
      },
      data: fig.data.map((t) => ({ ...t })),
    };
    expect(withViewState(fig, untouched)).toBe(fig);
  });

  it("handles any axis index and ignores look-alike keys and unusable ranges", () => {
    const target: Record<string, unknown> = {};
    const changed = copyViewState(target, {
      xaxis3: { autorange: false, range: [1, 2] },
      yaxis12: { autorange: false, range: ["2026-01-01", "2026-02-01"] },
      xaxis4: { autorange: false, range: [1] },
      yaxis4: { autorange: false, range: [null, 5] },
      yaxis5: { autorange: false },
      zaxis: { autorange: false, range: [0, 1] },
      xaxisfoo: { autorange: false, range: [0, 1] },
      coloraxis: { autorange: false, range: [0, 1] },
      legend: { x: 1 },
      margin: { l: 10 },
    });
    expect(changed).toBe(true);
    expect(target).toEqual({
      xaxis3: { autorange: false, range: [1, 2] },
      yaxis12: { autorange: false, range: ["2026-01-01", "2026-02-01"] },
    });
  });

  it("reports no change for a missing / empty / untouched live layout", () => {
    const target: Record<string, unknown> = { xaxis: { title: "x" } };
    expect(copyViewState(target, undefined)).toBe(false);
    expect(copyViewState(target, null)).toBe(false);
    expect(copyViewState(target, {})).toBe(false);
    expect(copyViewState(target, { xaxis: { autorange: true, range: [0, 1] } })).toBe(false);
    expect(target).toEqual({ xaxis: { title: "x" } });
  });

  it("follows an on-screen autoscale when the figure itself pins a range", () => {
    // Raw heatmap-style axes with a fixed range; the user double-clicked (autoscale).
    const target: Record<string, unknown> = {
      xaxis: { title: "x", range: [-0.5, 20.5] },
      yaxis: { title: "y", range: [20.5, -0.5], autorange: false },
      xaxis2: { title: "auto" },
    };
    const changed = copyViewState(target, {
      xaxis: { autorange: true, range: [-1, 21] },
      yaxis: { autorange: "reversed", range: [21, -1] },
      xaxis2: { autorange: true, range: [0, 1] },
    });
    expect(changed).toBe(true);
    expect(target.xaxis).toEqual({ title: "x", autorange: true });
    expect(target.yaxis).toEqual({ title: "y", autorange: "reversed" });
    expect(target.xaxis2).toEqual({ title: "auto" }); // was automatic already
  });

  it("carries a zoom AND the 3D camera of every scene", () => {
    const target: Record<string, unknown> = { scene2: { aspectmode: "cube" } };
    copyViewState(target, {
      scene: { camera: { eye: { x: 1, y: 2, z: 3 } } },
      scene2: { camera: { eye: { x: 3, y: 2, z: 1 } }, bgcolor: "black" },
      scene3: { bgcolor: "black" },
      xaxis: { autorange: false, range: [0, 1] },
    });
    expect(target).toEqual({
      scene: { camera: { eye: { x: 1, y: 2, z: 3 } } },
      scene2: { aspectmode: "cube", camera: { eye: { x: 3, y: 2, z: 1 } } },
      xaxis: { autorange: false, range: [0, 1] },
    });
  });

  it("keeps traces hidden from the legend hidden in the export", () => {
    const fig = fitFigure();
    const snapshot = JSON.parse(JSON.stringify(fig));
    const liveData = fig.data.map((t) => ({ ...t }));
    (liveData[1] as any).visible = "legendonly";

    const out = withViewState(fig, { layout: {}, data: liveData });
    expect(out).not.toBe(fig);
    expect((out.data as any[])[1].visible).toBe("legendonly");
    expect((out.data as any[])[0]).toBe(fig.data[0]); // untouched traces are shared, not copied
    expect(out.layout).toBe(fig.layout);
    expect(fig).toEqual(snapshot);
  });

  it("does not guess when the live traces are not the figure's traces", () => {
    const fig = fitFigure();
    const hidden = (t: object) => ({ ...t, visible: "legendonly" });
    // different count
    expect(withTraceVisibility(fig.data, fig.data.slice(0, 2).map(hidden))).toBe(fig.data);
    // same count, different traces
    const renamed = fig.data.map((t, i) => hidden({ ...t, name: `other ${i}` }));
    expect(withTraceVisibility(fig.data, renamed)).toBe(fig.data);
    // nothing hidden
    expect(withTraceVisibility(fig.data, fig.data.map((t) => ({ ...t })))).toBe(fig.data);
    expect(withTraceVisibility(undefined, [])).toBeUndefined();
  });
});


describe("opaque background", () => {
  it("recognises fully transparent colours only", () => {
    for (const c of ["transparent", "rgba(0,0,0,0)", "RGBA(0, 0, 0, 0.0)", "rgba(255 255 255 / 0)", "hsla(0,0%,0%,0)"]) {
      expect(isFullyTransparent(c)).toBe(true);
    }
    for (const c of ["white", "#fff", "rgb(0,0,0)", "rgba(0,0,0,0.5)", "rgba(0,0,0,1)", undefined, null, 0]) {
      expect(isFullyTransparent(c)).toBe(false);
    }
  });

  it("exports a transparent-paper figure (heatmap, spectrum) on white", async () => {
    toImage.mockResolvedValue(PNG_B64);
    const heatmap = {
      data: [{ type: "heatmap", z: [[1, 2], [3, 4]] }],
      layout: { paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)" } as Record<string, unknown>,
    };
    await figureToBlob(heatmap, "png", EXPORT_PRESETS.heatmap);
    expect(toImage.mock.calls.at(-1)![0].layout.paper_bgcolor).toBe("#ffffff");
    expect(heatmap.layout.paper_bgcolor).toBe("rgba(0,0,0,0)"); // caller's figure untouched

    await figureToBlob(heatmap, "png", { ...EXPORT_PRESETS.heatmap, background: "transparent" });
    expect(toImage.mock.calls.at(-1)![0].layout.paper_bgcolor).toBe("rgba(0,0,0,0)");

    // an explicit paper colour is never overridden
    await figureToBlob({ data: [], layout: { paper_bgcolor: "#fafafa" } }, "png");
    expect(toImage.mock.calls.at(-1)![0].layout.paper_bgcolor).toBe("#fafafa");
  });
});
