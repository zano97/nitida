/* What the tests of the map page share. The answers are the ones the server gives for a
 * synthetic map of 4 × 3 pixels with two peaks, rigid limits and one flat spectrum. */
import { Children, type ReactElement, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import type { PlotlyPointEvent } from "@/components/charts/PlotlyChart";
import type {
  DataInfoResponse, FitResultResponse, FitSpec, MapPointParams, MapResultsResponse, MapRunInfo,
} from "@/types/api";

export const dataInfo: DataInfoResponse = {
  loaded: true, num_points: 2400, num_spectra: 12, x_range: [0, 1.5], y_range: [0, 1], shift_range: [200, 598],
  data_mode: "map", sample_coords: null, background_subtracted: false, has_crop: false, has_fit: true,
  has_map_results: true, mva_version: 2,
};

export const spec: FitSpec = {
  num_peaks: 2, peak_shape: "lorentzian", method: "lmfit",
  peaks: [{ position: 383, width: 6 }, { position: 408, width: 7 }],
  labels: ["E2g", null],
  use_rigid_constraints: true,
  rigid_constraints: {
    "0": { position: [373, 393], width: [3, 12] },
    "1": { position: [398, 418], width: [3.5, 14] },
  },
  max_shift: null,
};

const limit = (min: number, max: number | null, user: boolean) => ({ min, max, user, pixels_at_limit: 0 });
const NO_HEIGHT = { pixels_at_zero: 0, pixels_off_scale: 0 };
const limits = [
  { amplitude: { ...limit(0, null, false), ...NO_HEIGHT }, position: limit(373, 393, true), fwhm: limit(3, 12, true) },
  { amplitude: { ...limit(0, null, false), ...NO_HEIGHT }, position: limit(398, 418, true), fwhm: limit(3.5, 14, true) },
];

export const run: MapRunInfo = {
  spec, limits,
  engine: "Enhanced: three starts per pixel, then the best neighbour's solution",
  use_neighbours: true,
  reference: {
    x: 1, y: 0.5, r_squared: 0.99939,
    peaks: [
      { index: 1, position: 383.00699, amplitude: 882.32933, fwhm: 5.95782, eta: 1 },
      { index: 2, position: 407.98634, amplitude: 973.21512, fwhm: 7.00922, eta: 1 },
    ],
  },
  peak_ids: ["E2g-id", "A1g-id"], warnings: [], pixels: 12, pixels_fitted: 11, pixels_failed: 1,
  failure_reasons: { "the spectrum is flat": 1 }, failed_pixels: [[1.5, 1]],
  r_squared_median: 0.9993, r_squared_min: 0.99908, seconds: 0.29, fitted_at: "2026-01-02T10:30:00+00:00",
};

const parameters = [
  "peak1_pos", "peak1_amp", "peak1_fwhm", "peak2_pos", "peak2_amp", "peak2_fwhm", "fit_redchi", "r_squared", "ratio_p1_p2",
];
export const results: MapResultsResponse = {
  available_parameters: parameters, formula_names: parameters,
  num_points: 12, x_values: [0, 0.5, 1, 1.5], y_values: [0, 0.5, 1], map_results_version: 2, refitted_pixels: 0, info: run,
};

/** The next map: one more peak comes before E2g, which is number 2 now. */
export const nextMap: MapResultsResponse = {
  ...results, map_results_version: 3, info: { ...run, peak_ids: ["new-id", "E2g-id"] },
};

export const fittedPixel: MapPointParams = {
  x: 0.5, y: 0.5, fitted: true, reason: null, num_peaks: 2, peak_shape: "lorentzian", method: "lmfit",
  popt: [838.40863, 383.00589, 3.01204, 0, 963.18503, 407.98482, 3.52135, 0, 49.99],
  peaks: [
    { amplitude: 838.40863, position: 383.00589, fwhm: 6.02409, eta: 1, sigma: 3.01204, at_limit: [] },
    { amplitude: 963.18503, position: 407.98482, fwhm: 7.04271, eta: 1, sigma: 3.52135, at_limit: [] },
  ],
  reference: run.reference.peaks, limits, warnings: [], r_squared: 0.99934, refitted: false, without_limits: false,
  original: null,
};

export const failedPixel: MapPointParams = {
  ...fittedPixel, x: 1.5, y: 1, fitted: false, reason: "the spectrum is flat", popt: null, peaks: [], r_squared: null,
};

/** The last fit of the Fit page, made with `spec`. */
export const lastFit = {
  success: true, spec, stale: false, warnings: [], r_squared: 0.999, redchi: 1,
  peaks: run.reference.peaks, fit_context: { fitted_at: "2026-01-02T10:00:00+00:00" },
} as unknown as FitResultResponse;

/** A heatmap or a surface with its grid as Plotly's Python library writes it. */
export const encodedGrid = (values: number[], shape: string) => ({
  dtype: "f8", bdata: Buffer.from(new Float64Array(values).buffer).toString("base64"), shape,
});

/** What the charts on screen were given last, and clicks on the one that takes them. */
export const chart = {
  figure: undefined as any,
  /** On a cell or a point: the chart says which trace it belongs to. `z` is missing in a gap. */
  click: (_at: PlotlyPointEvent) => {},
  /** Where there is nothing: only the position. */
  clickBeside: (_at: { x: number; y: number }) => {},
};
/** For `vi.mock("@/components/charts/PlotlyChart", …)`. */
export const recordedChart = {
  PlotlyChart: ({ figure, onPointClick }: any) => {
    chart.figure = figure;
    if (figure && onPointClick) {
      chart.click = (at) => act(() => onPointClick({ ...at, traceName: figure.data[0].name }));
      chart.clickBeside = (at) => act(() => onPointClick(at));
    }
    return null;
  },
};

/** For `vi.mock("@/components/ui/select", …)`: Radix's opens on a real pointer event, which jsdom has not got. */
export const nativeSelect = {
  Select: ({ value, onValueChange, children }: any) => (
    <select aria-label={(Children.toArray(children)[0] as ReactElement).props["aria-label"]}
      value={value} onChange={(e) => onValueChange(e.target.value)}>{children}</select>
  ),
  SelectTrigger: () => null,
  SelectValue: () => null,
  SelectContent: ({ children }: any) => <>{children}</>,
  SelectItem: ({ value, children }: any) => <option value={value}>{children}</option>,
};

export function renderMap(
  ui: ReactNode,
  // As in the app, an answer is fresh until something says that it is not.
  client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 120_000 } } }),
) {
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
  return client;
}

export function type(label: string, value: string) {
  const field = screen.getByLabelText(label, { selector: "input" });
  fireEvent.change(field, { target: { value } });
  fireEvent.keyDown(field, { key: "Enter" });
}

export const choose = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
export const press = (name: string | RegExp) => fireEvent.click(screen.getByRole("button", { name }));
export const button = (name: string | RegExp) => screen.getByRole<HTMLButtonElement>("button", { name });
