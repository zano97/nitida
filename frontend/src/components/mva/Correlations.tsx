import { useMemo } from "react";

import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { getCorrelation, type MvaCorrelation } from "@/api/mva";
import type { PlotlyJSON } from "@/types/api";
import { fixed } from "@/utils/format";
import { Problem } from "./controls";
import { classColor } from "./methods";
import { useResultPart } from "./useJob";

const RED = "#b2182b";
const BLUE = "#2166ac";
/** So many quantities along the spectra are lines in one plot, more of them are the rows of a coloured table. */
const MOST_LINES = 6;

/** The numbers of a correlation: a figure of all of them, and the strongest ones by name. */
export function Correlations({ id }: { id: string }) {
  const { data, error } = useResultPart(id, ["correlation"], () => getCorrelation(id));
  if (error) return <Problem error={error} />;
  return data ? <Numbers result={data} /> : null;
}

function Numbers({ result }: { result: MvaCorrelation }) {
  const asLines = !!result.feature_axis && result.target_names.length <= MOST_LINES;
  const figure = useMemo(() => (asLines ? lines(result) : heatmap(result)), [result, asLines]);
  const rows = useMemo(() => strongest(result), [result]);
  // Below 1e-300 a number in a computer is 0, which is never the probability.
  const small = (value: number | null | undefined) => (value == null ? "–" : value ? value.toExponential(1) : "< 1e-300");
  return (
    <>
      <p className="text-xs text-muted-foreground">
        {asLines
          ? "Near 1: both go up together. Near -1: one goes down when the other goes up. Near 0: nothing in common."
          : "Red: both go up together. Blue: one goes down when the other goes up. Empty: no value."}
      </p>
      <PlotlyChart figure={figure} height={asLines ? 380 : 480} />
      <p className="text-xs font-semibold">The strongest ones</p>
      <div className="max-h-[220px] overflow-auto rounded border">
        <table className="w-full text-xs">
          <thead className="sticky top-0 bg-muted">
            <tr>
              <th className="px-2 py-1 text-left">Feature</th>
              <th className="px-2 py-1 text-left">Compared with</th>
              <th className="px-2 py-1 text-right">r</th>
              <th className="px-2 py-1 text-right">p</th>
              {result.q_values && <th className="px-2 py-1 text-right">q</th>}
              <th className="px-2 py-1 text-right">Spectra</th>
            </tr>
          </thead>
          <tbody className="font-mono">
            {rows.map(({ i, j, r }) => (
              <tr key={`${i} ${j}`} className="odd:bg-muted/20">
                <td className="px-2 py-1">{result.feature_names[i]}</td>
                <td className="px-2 py-1">{result.target_names[j]}</td>
                <td className="px-2 py-1 text-right">{fixed(r, 3)}</td>
                <td className="px-2 py-1 text-right">{small(result.p_values[i][j])}</td>
                {result.q_values && <td className="px-2 py-1 text-right">{small(result.q_values[i][j])}</td>}
                <td className="px-2 py-1 text-right">{result.n[j]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

const PAPER = { plot_bgcolor: "white", paper_bgcolor: "white" };
const SHIFT = { text: "Raman shift (cm⁻¹)" };

/** r of every quantity along the spectrum. */
function lines({ correlation, target_names, feature_axis }: MvaCorrelation): PlotlyJSON {
  const axis = { gridcolor: "#eee", linecolor: "#ccc", mirror: true };
  return {
    data: target_names.map((name, j) => ({
      type: "scatter", mode: "lines", name, x: feature_axis, y: correlation.map((row) => row[j]),
      line: { color: classColor(j), width: 1.8 }, hovertemplate: "%{x} cm⁻¹<br>r = %{y:.3f}",
    })),
    layout: {
      ...PAPER, margin: { t: 40, b: 50, l: 60, r: 30 }, showlegend: true,
      legend: { orientation: "h", y: -0.18, x: 0.5, xanchor: "center" },
      xaxis: { ...axis, title: SHIFT }, yaxis: { ...axis, title: { text: "r" }, range: [-1.05, 1.05], zerolinecolor: "#999" },
    },
  };
}

function heatmap({ correlation, feature_names, target_names, feature_axis }: MvaCorrelation): PlotlyJSON {
  // The points of the spectra are an axis; other features have only names.
  const cells = feature_axis
    ? { x: feature_axis, y: target_names, z: target_names.map((_, j) => correlation.map((row) => row[j])) }
    : { x: target_names, y: feature_names, z: correlation };
  return {
    data: [{
      ...cells, type: "heatmap", zmin: -1, zmax: 1, colorscale: [[0, BLUE], [0.5, "#f7f7f7"], [1, RED]],
      colorbar: { title: { text: "r" }, thickness: 14 },
      hovertemplate: `%{y}<br>%{x}${feature_axis ? " cm⁻¹" : ""}<br>r = %{z:.3f}<extra></extra>`,
    }],
    layout: {
      ...PAPER, margin: { t: 40, b: 80, l: 60, r: 20 },
      // Names lie flat, slanted or upright: whichever leaves them apart.
      xaxis: { automargin: true, ...(feature_axis ? { title: SHIFT } : { type: "category" }) },
      yaxis: { automargin: true, type: "category", autorange: "reversed" },
    },
  };
}

/** The 15 pairs that are the least likely to be chance, every one once, also where a quantity is a feature and a
 *  target. With itself it is none of them: it has no p value there. */
export function strongest({ correlation, p_values, feature_names, target_names, n }: MvaCorrelation) {
  const asFeature = target_names.map((name) => feature_names.indexOf(name));
  const isSecond = (i: number, j: number) =>
    asFeature[j] >= 0 && asFeature[j] < i && target_names.includes(feature_names[i]);
  // Where p is too small for a computer: it goes like (1 - r²) to the power of n/2.
  const exponent = ({ r, j }: { r: number; j: number }) => n[j] * Math.log1p(-(r ** 2));
  return correlation
    .flatMap((row, i) => row.map((r, j) => ({ i, j, r, p: p_values[i][j] })))
    .filter((pair): pair is { i: number; j: number; r: number; p: number } =>
      pair.r !== null && pair.p !== null && !isSecond(pair.i, pair.j))
    .sort((a, b) => a.p - b.p || exponent(a) - exponent(b))
    .slice(0, 15);
}
