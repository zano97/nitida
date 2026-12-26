/* Plotly theme overrides for Spectra brand.
 * Resolves live CSS variables from the root element so the charts stay
 * in sync with light/dark mode and any brand accent tweaks.
 */

const readable = new Map<string, string>();

/** A CSS colour as Plotly can read it. It does not know oklch(), which our palette is written in, and
 *  silently takes its own instead: dark blue text and a white grid, also on a dark page. */
function plotColor(value: string, fallback = "#808080"): string {
  if (/^(#|rgb|hsl)/.test(value)) return value;
  let color = readable.get(value);
  if (!color) {
    const context = document.createElement("canvas").getContext("2d")!;
    context.fillStyle = fallback;
    context.fillStyle = value; // stays at the fallback when the browser cannot read it either
    context.fillRect(0, 0, 1, 1);
    const [r, g, b, a] = context.getImageData(0, 0, 1, 1).data;
    color = `rgba(${r}, ${g}, ${b}, ${(a / 255).toFixed(3)})`;
    readable.set(value, color);
  }
  return color;
}

function cssVar(name: string, fallback: string): string {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value ? plotColor(value, fallback) : fallback;
}

/** Whether a figure brings its own background: it is shown as it will be saved, on white paper. */
export function onPaper(layout: Record<string, unknown> | undefined): boolean {
  const paper = layout?.paper_bgcolor;
  return typeof paper === "string" && !/^(transparent|rgba\(.*,\s*0(\.0+)?\))$/.test(paper);
}

function getSpectraPlotlyTheme(paper: boolean) {
  // On paper the colours are those of the light theme, whatever the page has.
  const color = paper ? (_name: string, light: string) => light : cssVar;
  const inkMuted = color("--ink-muted", "#5a5a62");
  const inkDim = color("--ink-dim", "#9a9aa2");
  const line = color("--line", "rgba(10,10,11,0.08)");
  const lineStrong = color("--line-strong", "rgba(10,10,11,0.14)");
  const accent = color("--accent", "#ef7b5c");

  const viz = [
    color("--viz-1", "#4fb8a3"),
    color("--viz-2", "#6c8ce8"),
    color("--viz-3", "#d2a84a"),
    color("--viz-4", "#c85e58"),
    color("--viz-5", "#a673c9"),
    color("--viz-6", "#74a887"),
  ];

  return {
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent",
    colorway: viz,
    font: {
      family: "IBM Plex Mono, ui-monospace, SFMono-Regular, monospace",
      size: 11,
      color: inkMuted,
    },
    xaxis: {
      gridcolor: line,
      gridwidth: 1,
      zeroline: false,
      linecolor: lineStrong,
      tickcolor: lineStrong,
      tickfont: { family: "IBM Plex Mono", color: inkMuted, size: 10 },
      title: { font: { family: "IBM Plex Mono", color: inkDim, size: 10 } },
    },
    yaxis: {
      gridcolor: line,
      gridwidth: 1,
      zeroline: false,
      linecolor: lineStrong,
      tickcolor: lineStrong,
      tickfont: { family: "IBM Plex Mono", color: inkMuted, size: 10 },
      title: { font: { family: "IBM Plex Mono", color: inkDim, size: 10 } },
    },
    legend: {
      bgcolor: "transparent",
      bordercolor: line,
      font: { family: "IBM Plex Mono", color: inkMuted, size: 10 },
    },
    modebar: {
      bgcolor: "transparent",
      color: inkMuted,
      activecolor: accent,
    },
    hoverlabel: {
      font: { family: "IBM Plex Mono", size: 11, color: color("--ink", "#0a0a0b") },
      // Its own background: the box would take the one of the chart, which lets the curves through.
      bgcolor: color("--panel-bg", "#ffffff"),
      bordercolor: lineStrong,
    },
    // 80px on the right leaves room for a heatmap colorbar (which Plotly
    // anchors at x=1.02 of the plot area by default). Chart traces that
    // need less can override via their own `layout.margin`.
    margin: { l: 56, r: 80, t: 24, b: 44 },
  };
}

/* Deep-merge a user layout with the Spectra theme, so user-provided
 * settings always win and we only fill in missing bits. */
export function mergeSpectraLayout<T extends Record<string, any>>(userLayout: T | undefined): any {
  const paper = onPaper(userLayout);
  const theme = getSpectraPlotlyTheme(paper);
  if (!userLayout) return theme;
  return {
    ...theme,
    ...userLayout,
    // The one of the figure is for the saved file. On screen, without paper, it is a part of the page.
    font: { ...theme.font, ...(userLayout.font ?? {}), ...(paper ? {} : { family: theme.font.family }) },
    xaxis: { ...theme.xaxis, ...(userLayout.xaxis ?? {}) },
    yaxis: { ...theme.yaxis, ...(userLayout.yaxis ?? {}) },
    legend: { ...theme.legend, ...(userLayout.legend ?? {}) },
    hoverlabel: { ...theme.hoverlabel, ...(userLayout.hoverlabel ?? {}) },
    modebar: { ...theme.modebar, ...(userLayout.modebar ?? {}) },
    margin: { ...theme.margin, ...(userLayout.margin ?? {}) },
    // Preserve paper/plot bgcolor unless the user set them explicitly.
    paper_bgcolor: userLayout.paper_bgcolor ?? theme.paper_bgcolor,
    plot_bgcolor: userLayout.plot_bgcolor ?? theme.plot_bgcolor,
  };
}
