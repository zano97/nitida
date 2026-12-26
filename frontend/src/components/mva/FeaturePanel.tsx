import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { MousePointer2, Trash2, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Panel } from "@/components/ui/Panel";
import { OptionalNumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { useTwoClickRegionDraw } from "@/components/charts/useTwoClickRegionDraw";
import { plain } from "@/components/map/modelText";
import { Notices } from "@/components/map/Notices";
import { useMapResults } from "@/components/map/useMapResults";
import { getReferenceSpectrum } from "@/api/mva";
import { useAppStore } from "@/store/appStore";
import type { DataInfoResponse, PlotlyJSON } from "@/types/api";
import { ButtonChoice, Choice, MethodCards } from "./controls";
import { MapQuantities } from "./MapQuantities";
import { builtOf, preprocessingText, resultName, type Method } from "./methods";
import { Preprocessing } from "./Preprocessing";
import type { Aggregator, BandMode, FeatureMode, MvaSlice } from "./state";

const MODES: Record<FeatureMode, Method> = {
  full_spectra: { label: "Full spectra", note: "Every point of the spectra is a feature" },
  bands: { label: "Bands", note: "One number for each range of Raman shifts" },
  peak_params: { label: "Peak parameters", note: "Positions, heights and FWHMs of the map analysis" },
};
const BAND_MODES: [BandMode, string][] = [["uniform", "Uniform"], ["custom", "Custom (draw)"], ["keypoints", "Keypoints"]];
const AGGREGATORS: Record<Aggregator, string> = {
  mean: "Mean", median: "Median", sum: "Sum", integral: "Area (integral)", max: "Maximum",
};
/** Of a keypoint, to each side, in cm⁻¹. */
const TOLERANCE = 5;

/** The numbers that stand for a spectrum in every method: one line says which, the choices open below it. */
export function FeaturePanel({ info }: { info: DataInfoResponse }) {
  const mva = useAppStore((s) => s.mva);
  const [open, setOpen] = useState(false);
  const built = builtOf(mva);
  return (
    <Panel bodyClassName="space-y-3">
      <div className="flex items-center justify-between gap-4">
        <p className="text-sm">
          <span className="text-muted-foreground">Compared by </span>
          <b>{MODES[mva.feature.mode].label.toLowerCase()}</b> · {preprocessingText(mva)}
          {built && <span className="text-muted-foreground"> · {built.n_rows} spectra × {built.n_cols} features</span>}
        </p>
        <Button size="sm" variant="outline" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Done" : "Change"}
        </Button>
      </div>
      <Notices lines={[
        ...(mva.lost.length
          ? [`Results that are gone: ${mva.lost.map(resultName).join(", ")}. The spectra or the map changed, or ` +
              "Nitida was closed during a calculation. Run the methods again to see them."] : []),
        ...(built?.n_left_out
          ? [`${built.n_left_out} of ${built.n_rows + built.n_left_out} spectra are left out: ` +
              built.left_out.map(({ reason, count }) => `${reason} (${count})`).join(", ") + "."] : []),
        ...(built?.notes ?? []),
      ]} />
      {open && (
        <div className="space-y-4 border-t pt-4">
          <Features isMap={info.data_mode === "map"} />
          <Preprocessing />
        </div>
      )}
      {/* Below the choices: it comes and goes with them, and must not move the buttons under the mouse. */}
      <Recommended info={info} />
    </Panel>
  );
}

/** Not required: the file may hold spectra that were prepared with another program. */
function Recommended({ info }: { info: DataInfoResponse }) {
  const { mode, bands } = useAppStore((s) => s.mva.feature);
  const wholeRange = mode === "full_spectra" || bands.submode === "uniform";
  const missing = [
    ...(info.background_subtracted ? [] : [<Link key="b" to="/background">subtract the background</Link>]),
    ...(info.has_crop || !wholeRange ? [] : [<Link key="c" to="/crop">crop to the range of the peaks</Link>]),
  ];
  if (!missing.length || mode === "peak_params") return null;
  return (
    <p className="text-xs [&_a]:font-medium [&_a]:underline [&_a]:underline-offset-4">
      Recommended first: {missing[0]}{missing[1] && <> and {missing[1]}</>}. Otherwise the methods mostly find
      differences of the background and noise, not of the peaks.
    </p>
  );
}

function Features({ isMap }: { isMap: boolean }) {
  const { mode, peak_params } = useAppStore((s) => s.mva.feature);
  const setMva = useAppStore((s) => s.setMva);
  const { parameters } = useMapResults();
  const choose = (chosen: FeatureMode) => {
    const nothing = !peak_params.derived.length && !peak_params.selected.some((p) => parameters.includes(p));
    // To start with, what the card says; without the ratios, which tell the same again.
    const selected = nothing ? parameters.filter((p) => /^peak\d+_(pos|amp|fwhm)$/.test(p)) : peak_params.selected;
    setMva({ feature: { mode: chosen, ...(chosen === "peak_params" && { peak_params: { selected } }) } });
  };
  return (
    <>
      <MethodCards large methods={MODES} value={mode} onChange={choose} />
      {mode === "bands" && <Bands />}
      {mode === "peak_params" && (
        parameters.length > 0 ? (
          <MapQuantities value={peak_params} onChange={(changed) => setMva({ feature: { peak_params: changed } })} />
        ) : (
          <p className="text-sm">
            {isMap ? (
              <>The peak parameters are the result of the map analysis. <Link to="/map" className="font-medium underline underline-offset-4">Run it first</Link>, then come back here.</>
            ) : (
              "The peak parameters are the result of the map analysis, and this file is not a map."
            )}
          </p>
        )
      )}
    </>
  );
}

function Bands() {
  const bands = useAppStore((s) => s.mva.feature.bands);
  const setMva = useAppStore((s) => s.setMva);
  const { submode, aggregator, uniform, custom, keypoints } = bands;
  const set = (changed: Partial<MvaSlice["feature"]["bands"]>) => setMva({ feature: { bands: changed } });

  const { data: mean, isFetching } = useQuery({ queryKey: ["mva", "reference-spectrum"], queryFn: getReferenceSpectrum });
  const [drawing, setDrawing] = useState(false);
  const [name, setName] = useState("");
  const { pendingStart, handlePointClick } = useTwoClickRegionDraw({
    enabled: drawing,
    onComplete: (min, max) => {
      set({ custom: [...custom, { min, max, name: name.trim() || undefined }] });
      setName("");
      setDrawing(false);
    },
    onCancel: () => setDrawing(false),
  });
  // What is listed below the chart is exactly what is used.
  const click = (at: { x: number }) => {
    const x = Number(plain(at.x, 1));
    if (submode === "keypoints") set({ keypoints: [...keypoints, { shift: x, tolerance: TOLERANCE }] });
    else handlePointClick({ x });
  };
  const figure = useMemo(() => mean && drawingBoard(mean, bands, pendingStart), [mean, bands, pendingStart]);

  const limit = (key: keyof typeof uniform, label: string, empty?: number) => (
    <div>
      <Label className="text-xs">{label}</Label>
      <OptionalNumberInput aria-label={label} className="mt-1" value={uniform[key]} min={key === "size" ? 0 : undefined}
        placeholder={empty === undefined ? undefined : plain(empty, 1)}
        onChange={(value) => set({ uniform: { ...uniform, [key]: value } })} />
    </div>
  );
  const listed = submode === "custom"
    ? custom.map(({ min, max, name: called }) => `${called ? `${called}: ` : ""}${plain(min, 1)} to ${plain(max, 1)} cm⁻¹`)
    : keypoints.map(({ shift, tolerance }) => `${plain(shift, 1)} ± ${plain(tolerance, 1)} cm⁻¹`);
  const remove = (gone: number) =>
    submode === "custom" ? set({ custom: custom.filter((_, i) => i !== gone) })
      : set({ keypoints: keypoints.filter((_, i) => i !== gone) });

  return (
    <div className="space-y-3 rounded-md border p-3">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <ButtonChoice value={submode} choices={BAND_MODES} onChange={(chosen) => { set({ submode: chosen }); setDrawing(false); }} />
        <div className="w-44">
          <Choice label="Value of a band" value={aggregator} choices={AGGREGATORS} onChange={(chosen) => set({ aggregator: chosen })} />
        </div>
      </div>

      {submode === "uniform" ? (
        <div className="grid grid-cols-3 gap-3">
          {limit("start", "Start (cm⁻¹)", mean?.shifts[0])}
          {limit("stop", "Stop (cm⁻¹)", mean?.shifts[mean.shifts.length - 1])}
          {limit("size", "Size of a band (cm⁻¹)")}
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            {submode === "custom" && (
              <>
                <Button size="sm" variant={drawing ? "default" : "outline"} onClick={() => setDrawing(!drawing)}>
                  {drawing ? <X className="h-3.5 w-3.5" /> : <MousePointer2 className="h-3.5 w-3.5" />}
                  {drawing ? "Cancel" : "Draw a band"}
                </Button>
                <Input aria-label="Name of the band" placeholder="Name (optional)" className="h-8 w-44 text-xs"
                  value={name} onChange={(e) => setName(e.target.value)} />
              </>
            )}
            <span>
              {submode === "keypoints" ? `Click the spectrum to add a keypoint (± ${TOLERANCE} cm⁻¹).`
                : !drawing ? "The mean of all spectra:"
                  : pendingStart === null ? "Click where the band starts."
                    : `It starts at ${plain(pendingStart, 1)} cm⁻¹. Click where it stops.`}
            </span>
          </div>
          <PlotlyChart figure={figure} height={280} loading={isFetching} onCursorClick={click} />
          <ul className="space-y-1">
            {listed.map((text, i) => (
              <li key={i} className="flex items-center justify-between rounded bg-muted/40 px-2 py-1 text-xs">
                <span className="font-mono">{text}</span>
                <button type="button" aria-label={`Remove ${text}`} onClick={() => remove(i)} className="p-0.5 hover:text-destructive">
                  <Trash2 className="h-3 w-3" />
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

/** The mean spectrum with the bands or the keypoints, and the start of the band that is being drawn. */
function drawingBoard(
  { shifts, intensities }: { shifts: number[]; intensities: number[] },
  { submode, custom, keypoints }: MvaSlice["feature"]["bands"],
  pendingStart: number | null,
): PlotlyJSON {
  const across = (x0: number, x1: number, style: object) => ({ xref: "x", yref: "paper", x0, x1, y0: 0, y1: 1, ...style });
  const band = (from: number, to: number) => across(from, to, {
    type: "rect", fillcolor: "rgba(255,138,130,0.16)", line: { color: "rgba(255,138,130,0.6)", width: 1 },
  });
  const shapes = submode === "custom"
    ? custom.map(({ min, max }) => band(min, max))
    : keypoints.map(({ shift, tolerance }) => band(shift - tolerance, shift + tolerance));
  if (pendingStart !== null) {
    shapes.push(across(pendingStart, pendingStart, {
      type: "line", line: { color: "rgb(255,138,130)", width: 2, dash: "dash" },
    }));
  }
  return {
    data: [{
      x: shifts, y: intensities, type: "scatter", mode: "lines", hoverinfo: "x+y",
      line: { color: "rgb(61,187,174)", width: 1.4 },
    }],
    layout: {
      margin: { t: 12, b: 44, l: 60, r: 16 }, shapes,
      xaxis: { title: { text: "Raman shift (cm⁻¹)" } }, yaxis: { title: { text: "Intensity" } },
    },
  };
}
