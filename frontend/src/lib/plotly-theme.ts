/* Plotly theme overrides for Spectra brand.
 * Resolves live CSS variables from the root element so the charts stay
 * in sync with light/dark mode and any brand accent tweaks.
 */

function cssVar(name: string, fallback: string): string {
  if (typeof window === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

export function getSpectraPlotlyTheme() {
  const ink = cssVar("--ink", "#0a0a0b");
  const inkMuted = cssVar("--ink-muted", "#5a5a62");
  const inkDim = cssVar("--ink-dim", "#9a9aa2");
  const line = cssVar("--line", "rgba(10,10,11,0.08)");
  const lineStrong = cssVar("--line-strong", "rgba(10,10,11,0.14)");
  const accent = cssVar("--accent", "#ef7b5c");

  const viz = [
    cssVar("--viz-1", "#4fb8a3"),
    cssVar("--viz-2", "#6c8ce8"),
    cssVar("--viz-3", "#d2a84a"),
    cssVar("--viz-4", "#c85e58"),
    cssVar("--viz-5", "#a673c9"),
    cssVar("--viz-6", "#74a887"),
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
      font: { family: "IBM Plex Mono", size: 11 },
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
  const theme = getSpectraPlotlyTheme();
  if (!userLayout) return theme;
  return {
    ...theme,
    ...userLayout,
    font: { ...theme.font, ...(userLayout.font ?? {}) },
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
