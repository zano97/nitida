/* The figures of the Fit page. The server draws them and says what each trace is in
 * `meta`; colours, names and sizes are the user's and are put on here. */
import { peakColor } from "@/lib/peakModel";
import type { FitPreview, FontSizes, PlotlyJSON } from "@/types/api";

interface Trace {
  name?: string;
  meta?: { role?: string; peak?: number; top?: [number, number] };
  marker?: Record<string, unknown>;
  line?: Record<string, unknown>;
  [key: string]: unknown;
}

interface Axis {
  title?: { text?: string; font?: Record<string, unknown> };
  tickfont?: Record<string, unknown>;
  [key: string]: unknown;
}

const rgba = (hex: string, alpha: number): string => {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
};

export interface FitFigureStyle {
  fonts: FontSizes;
  colors: { data: string; fit: string };
  /** Empty = the name the server gives: "SNIP Background" says more than "Background". */
  legends: { data: string; fit: string; background: string };
  /** By peak; empty = "Peak N". */
  peakNames: string[];
  /** The user's own colours by peak; the others get the default ones. */
  peakColors: string[];
  fillOpacity: number;
}

/** The fit figure of the server with the user's names, colours and font sizes. */
export function styledFitFigure(figure: PlotlyJSON, style: FitFigureStyle): PlotlyJSON {
  const data = (figure.data as Trace[]).map((trace) => {
    const { role, peak = 1 } = trace.meta ?? {};
    if (role === "data") {
      return {
        ...trace,
        name: style.legends.data || trace.name,
        marker: { ...trace.marker, color: style.colors.data },
      };
    }
    if (role === "fit") {
      return {
        ...trace,
        name: style.legends.fit || trace.name,
        line: { ...trace.line, color: style.colors.fit },
      };
    }
    if (role === "background") return { ...trace, name: style.legends.background || trace.name };
    if (role === "peak") {
      const color = peakColor(peak - 1, style.peakColors);
      return {
        ...trace,
        name: style.peakNames[peak - 1] || trace.name,
        line: { ...trace.line, color },
        fillcolor: rgba(color, style.fillOpacity),
      };
    }
    return trace;
  });

  const layout: Record<string, unknown> = { ...figure.layout };
  const { fonts } = style;
  for (const key of ["xaxis", "yaxis", "xaxis2", "yaxis2"]) {
    const axis = layout[key] as Axis | undefined;
    if (!axis) continue;
    layout[key] = {
      ...axis,
      ...(axis.title ? { title: { ...axis.title, font: { ...axis.title.font, size: fonts.axes } } } : {}),
      tickfont: { ...axis.tickfont, size: fonts.ticks },
    };
  }
  const { title, legend } = layout as { title?: Axis["title"]; legend?: { font?: object } };
  layout.title = { ...title, font: { ...title?.font, size: fonts.title } };
  layout.legend = { ...legend, font: { ...legend?.font, size: fonts.legend } };
  return { ...figure, data, layout };
}

/** An entry of the legend under the chart: click it to hide what it stands for. */
export interface LegendEntry {
  key: string;
  name: string;
  color: string;
  /** Number of the peak in the fit, from 1. */
  peak?: number;
}

const keyOf = ({ meta }: Trace): string => (meta?.peak ? `peak-${meta.peak}` : meta?.role ?? "");

/** What a styled fit figure shows: data, fit, background, then the peaks. */
export function fitLegend(figure: PlotlyJSON): LegendEntry[] {
  const order = ["data", "fit", "background", "peak"];
  return (figure.data as Trace[])
    .filter((trace) => order.includes(trace.meta?.role ?? ""))
    .sort((a, b) => order.indexOf(a.meta!.role!) - order.indexOf(b.meta!.role!))
    .map((trace) => ({
      key: keyOf(trace),
      name: trace.name ?? "",
      color: String((trace.meta!.role === "data" ? trace.marker : trace.line)?.color ?? ""),
      peak: trace.meta!.peak,
    }));
}

/** The figure without the hidden entries of its legend. */
export function withoutHidden(figure: PlotlyJSON, hidden: ReadonlySet<string>): PlotlyJSON {
  return hidden.size === 0 ? figure
    : { ...figure, data: (figure.data as Trace[]).filter((trace) => !hidden.has(keyOf(trace))) };
}

const numbers = (at: { x: number; y: number; text: string }[]) => ({
  type: "scatter", mode: "text",
  x: at.map((p) => p.x), y: at.map((p) => p.y), text: at.map((p) => p.text),
  textposition: "top center",
  // No colour: that of the page's text, light or dark. These charts are never saved.
  textfont: { size: 13, family: "IBM Plex Sans, sans-serif" },
  cliponaxis: false,
  hoverinfo: "skip", showlegend: false,
});

/** The fit figure as the working chart of the page: all the room to the plot, with the
 *  number of each peak on it. The page has the title and the legend. */
export function workingFitFigure(figure: PlotlyJSON): PlotlyJSON {
  const tops = (figure.data as Trace[]).flatMap(({ meta }) =>
    meta?.role === "peak" && meta.top ? [{ x: meta.top[0], y: meta.top[1], text: String(meta.peak) }] : []);
  return {
    ...figure,
    data: [...figure.data, numbers(tops)],
    layout: {
      ...figure.layout,
      title: undefined, height: undefined, showlegend: false,
      margin: { l: 75, r: 16, t: 16, b: 56 },
      uirevision: "fit",
    },
  };
}

/** The fit figure as it will be saved. */
export function finalFitFigure(figure: PlotlyJSON): PlotlyJSON {
  return {
    ...figure,
    layout: {
      ...figure.layout,
      height: undefined,
      // The legend under the chart hides the traces, here and in the file.
      legend: { ...(figure.layout.legend as object | undefined), itemclick: false, itemdoubleclick: false },
    },
  };
}

/** One start curve: which component of the preview it is and how to draw it. */
export interface StartCurve {
  component: number;
  /** Written on it: the one of the peak in the table. */
  number: number;
  position: number;
  color: string;
  emphasis?: boolean;
}

/**
 * Dashed curves the fit would start from, over the spectrum. `original`: the figure
 * shows the original data, so the subtracted background goes back under the curves.
 */
export function withStartCurves(
  figure: PlotlyJSON,
  preview: FitPreview,
  curves: StartCurve[],
  { total, original }: { total: boolean; original: boolean },
): PlotlyJSON {
  const x = preview.raman_shift;
  const nearest = (position: number) =>
    x.reduce((best, v, i) => (Math.abs(v - position) < Math.abs(x[best] - position) ? i : best), 0);
  const floor = original ? preview.background : null;
  const lift = (y: number[]) => (floor ? y.map((v, i) => v + floor[i]) : y);
  const line = (y: number[], color: string, width: number, name: string) => ({
    type: "scatter", mode: "lines", x, y, name,
    line: { color, width, dash: "dash" },
    hoverinfo: "skip", showlegend: false,
  });

  const sum = lift(preview.total);
  const shown = curves.map((curve) => ({
    ...curve, y: lift(preview.components[curve.component].map((v) => v + preview.baseline)),
  }));
  return {
    ...figure,
    data: [
      ...figure.data,
      ...shown.map((c) => line(c.y, c.color, c.emphasis ? 3 : 1.75, `Start ${c.number}`)),
      ...(total && shown.length > 1 ? [line(sum, "#8a8a92", 1.5, "Start")] : []),
      // Above the sum, which is where the data are.
      numbers(shown.map((c) => ({
        x: c.position, y: sum[nearest(c.position)],
        text: c.emphasis ? `<b>${c.number}</b>` : String(c.number),
      }))),
    ],
  };
}

/** The spectrum as the working chart of the page: tight margins. The zoom stays while the peaks
 *  over it change. */
export function workingSpectrumFigure(figure: PlotlyJSON): PlotlyJSON {
  return {
    ...figure,
    layout: {
      ...figure.layout,
      showlegend: false,
      margin: { l: 70, r: 16, t: 16, b: 52 },
      uirevision: "spectrum",
    },
  };
}
