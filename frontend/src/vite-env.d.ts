/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL: string;
  /** The version in package.json. */
  readonly VITE_APP_VERSION: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}

declare module "react-plotly.js" {
  import * as React from "react";
  import * as Plotly from "plotly.js";

  export interface PlotParams {
    data: Plotly.Data[];
    layout?: Partial<Plotly.Layout>;
    frames?: Plotly.Frame[];
    config?: Partial<Plotly.Config>;
    revision?: number;
    style?: React.CSSProperties;
    className?: string;
    onInitialized?: (figure: Readonly<Plotly.Figure>, graphDiv: Readonly<HTMLElement>) => void;
    onUpdate?: (figure: Readonly<Plotly.Figure>, graphDiv: Readonly<HTMLElement>) => void;
    onPurge?: (figure: Readonly<Plotly.Figure>, graphDiv: Readonly<HTMLElement>) => void;
    onError?: (err: Readonly<Error>) => void;
    divId?: string;
    useResizeHandler?: boolean;
    debug?: boolean;
    onClick?: (event: Plotly.PlotMouseEvent) => void;
    onHover?: (event: Plotly.PlotMouseEvent) => void;
    onRelayout?: (event: Plotly.PlotRelayoutEvent) => void;
  }

  const Plot: React.ComponentType<PlotParams>;
  export default Plot;
}

// The dist bundle react-plotly.js loads internally. Imported directly (lazily) by
// src/lib/plotlyExport.ts for Plotly.toImage, so there is only ONE Plotly copy.
declare module "plotly.js/dist/plotly" {
  import * as Plotly from "plotly.js";
  export default Plotly;
}
