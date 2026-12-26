import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { MapPin, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { Notices } from "@/components/map/Notices";
import { pixelText, spectrumText, valueText } from "@/components/map/modelText";
import { reasonOf } from "@/api/client";
import { getDataInfo } from "@/api/data";
import { getPixel, getPositions } from "@/api/mva";
import type { PlotlyJSON } from "@/types/api";
import { useResultPart } from "./useJob";

const AXIS = { gridcolor: "#eee", linecolor: "#ccc", mirror: true };
const PAPER = { plot_bgcolor: "white", paper_bgcolor: "white" };

/** Where every pixel of the map is, by its number. */
export const usePositions = () => useQuery({ queryKey: ["mva", "positions"], queryFn: getPositions }).data;

/** The spectrum of a pixel, what the method made of it, and where it is on the map. */
export function PointInspector({ result, pixel, onClose }: {
  /** Number of the result. */
  result: string;
  pixel: number;
  onClose: () => void;
}) {
  const { data, error, isFetching } = useResultPart(result, ["pixel", pixel], () => getPixel(result, pixel));
  const { x, y } = usePositions() ?? {};
  const names = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo }).data?.spectrum_names;
  const spectrum = useMemo((): PlotlyJSON | undefined => data && {
    data: [{
      x: data.shifts, y: data.intensities, type: "scatter", mode: "lines", line: { color: "#0072B2", width: 1.4 },
      hovertemplate: "%{x:.6~g} cm⁻¹<br>%{y:.4g}<extra></extra>",
    }],
    layout: {
      ...PAPER, margin: { t: 10, b: 42, l: 60, r: 20 },
      xaxis: { ...AXIS, title: { text: "Raman shift (cm⁻¹)" } }, yaxis: { ...AXIS, title: { text: "Intensity" } },
    },
  }, [data]);
  const place = useMemo(() => (x && y ? placeOnMap(x, y, pixel) : undefined), [x, y, pixel]);

  return (
    <Card className="border-primary/40 shadow-sm">
      <CardHeader className="flex-row items-center justify-between space-y-0 py-3">
        <CardTitle className="flex items-center gap-2 text-sm">
          <MapPin className="h-3.5 w-3.5 text-primary" />
          {x && y ? `Pixel ${pixelText(x[pixel], y[pixel])} · spectrum #${pixel}` : `Spectrum ${spectrumText(pixel, names)}`}
        </CardTitle>
        <Button size="sm" variant="ghost" onClick={onClose} aria-label="Close the spectrum"><X className="h-3.5 w-3.5" /></Button>
      </CardHeader>
      <CardContent className="space-y-3 pt-0">
        {error && <p role="alert" className="text-xs text-destructive">{reasonOf(error)}</p>}
        {data?.left_out && <Notices lines={[`This spectrum has no part in the result: ${data.left_out}.`]} />}
        {!!data?.values.length && (
          <p className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
            {data.values.map(({ name, value }) => (
              <span key={name}>
                {name}: <span className="font-mono text-foreground">{typeof value === "number" ? valueText(value) : value}</span>
              </span>
            ))}
          </p>
        )}
        <div className={place ? "grid gap-3 lg:grid-cols-[1fr_280px]" : ""}>
          <PlotlyChart figure={spectrum} height={240} loading={isFetching} />
          {place && <PlotlyChart figure={place} height={240} />}
        </div>
      </CardContent>
    </Card>
  );
}

/** The measured pixels in grey, with a ring around one of them. */
function placeOnMap(x: number[], y: number[], pixel: number): PlotlyJSON {
  const grey = "#cbd5e1";
  const axis = { ...AXIS, showgrid: false, zeroline: false, constrain: "domain" };
  return {
    data: [
      { type: "heatmap", x, y, z: x.map(() => 0), colorscale: [[0, grey], [1, grey]], showscale: false, hoverinfo: "skip" },
      {
        type: "scatter", mode: "markers", x: [x[pixel]], y: [y[pixel]], hoverinfo: "skip",
        marker: { size: 16, color: "#E53935", symbol: "circle-open", line: { width: 3 } },
      },
    ],
    layout: {
      ...PAPER, margin: { t: 10, b: 42, l: 50, r: 10 }, showlegend: false,
      xaxis: { ...axis, title: { text: "x (μm)" } },
      yaxis: { ...axis, title: { text: "y (μm)" }, scaleanchor: "x", scaleratio: 1 },
    },
  };
}
