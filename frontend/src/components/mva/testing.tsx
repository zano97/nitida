/* What the tests of the Multivariate page share: a synthetic map of 4 × 3 pixels, written column by
 * column from the top, without the pixel (1, 0.5). */
import { useEffect, useRef } from "react";
import { act } from "@testing-library/react";

import type { MvaFeatures, MvaPixel, MvaResult } from "@/api/mva";
import { dataInfo as mapInfo, nativeSelect as select } from "@/components/map/testing";
import type { DataInfoResponse } from "@/types/api";

const places = [0, 0.5, 1, 1.5].flatMap((x) => [1, 0.5, 0].map((y) => ({ x, y })))
  .filter(({ x, y }) => x !== 1 || y !== 0.5);
export const positions = { x: places.map(({ x }) => x), y: places.map(({ y }) => y) };
export const numberAt = (x: number, y: number) => places.findIndex((place) => place.x === x && place.y === y);

export const dataInfo: DataInfoResponse = {
  ...mapInfo, num_spectra: places.length, background_subtracted: true, has_crop: true, mva_version: 3,
};

export const features: MvaFeatures = {
  feature_matrix_id: "features-1", n_rows: 11, n_cols: 200, has_xy: true, n_left_out: 0, left_out: [], notes: [],
};

export const pcaResult: MvaResult = {
  views: ["scores_scatter", "spatial_score_map", "scree", "loadings"],
  facts: [{ label: "Explained variance", value: "98.2 % with 5 components" }], notes: [],
};

export const pixelResult: MvaPixel = {
  shifts: [300, 301], intensities: [5, 7], values: [{ name: "PC1", value: 0.12345 }], left_out: null,
};

/** The figures of the server: what a click on them carries is what counts here. */
export const figures: Record<string, any> = {
  scores_scatter: { data: [{ type: "scattergl", mode: "markers", x: [1], y: [2], customdata: [[7, "x 1.5, y 1"]] }], layout: {} },
  spatial_score_map: { data: [{ type: "heatmap", name: "PC1", z: [[1]] }], layout: {} },
  scree: { data: [{ type: "bar", x: [1], y: [90] }], layout: {} },
  loadings: { data: [{ type: "scatter", mode: "lines", x: [300], y: [0.1] }], layout: {} },
};

/** What the server says to a request that it refuses. */
export const refusal = (status: number, detail: string) => Object.assign(new Error(`status ${status}`), {
  response: { status, data: { detail } },
});

interface Chart {
  figure?: any;
  height?: number;
  loading?: boolean;
  onPointClick?: (at: any) => void;
  onCursorClick?: (at: { x: number; y: number }) => void;
}
const charts = new Set<Chart>();
/** For `vi.mock("@/components/charts/PlotlyChart", …)`. */
export const recordedCharts = {
  PlotlyChart: (props: Chart) => {
    const chart = useRef<Chart>({}).current;
    Object.assign(chart, { onPointClick: undefined, onCursorClick: undefined }, props);
    useEffect(() => {
      charts.add(chart);
      return () => void charts.delete(chart);
    }, [chart]);
    return props.loading ? <span>Loading chart…</span> : null;
  },
};
/** The charts on screen with this height: of a result 420, of a pixel 240, to draw on 280, of correlations 480. */
export const chartsOf = (height: number) => [...charts].filter((chart) => chart.height === height && chart.figure);
export const resultChart = () => chartsOf(420)[0];
/** A click on the first trace of a result, or beside it. */
export const click = (at: object, onData = true) =>
  act(() => resultChart().onPointClick!({ ...at, ...(onData ? { traceName: resultChart().figure.data[0].name } : {}) }));
export const draw = (x: number) => act(() => chartsOf(280)[0].onCursorClick!({ x, y: 0 }));

/** For `vi.mock("@/components/ui/select", …)`: like the one of the map page, and says what cannot be chosen. */
export const nativeSelect = {
  ...select,
  Select: ({ disabled, ...props }: any) => <fieldset disabled={disabled}>{select.Select(props)}</fieldset>,
  SelectItem: ({ value, disabled, children }: any) => <option value={value} disabled={disabled}>{children}</option>,
};
