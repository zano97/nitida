import { useLayoutEffect, useState, useRef } from "react";
import { createPortal } from "react-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Eye, MapPin, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { spectrumText } from "@/components/map/modelText";
import { getSpectrumPlot } from "@/api/visualization";
import { getDataInfo, getInitialSpectrum, getSpectrum, setSample } from "@/api/data";
import { useAppStore } from "@/store/appStore";
import type { PlotlyJSON } from "@/types/api";

type Pixel = { x: number; y: number };

export function QuickSpectrumViewer() {
  const { data: info } = useQuery({
    queryKey: ["data", "info"],
    queryFn: getDataInfo,
    staleTime: 10_000,
  });

  const dataMode = info?.data_mode ?? "map";

  // The spectrum every page works on: the one that was picked, else the centre of the map.
  const { data: sample } = useQuery({
    queryKey: ["data", "sample", info?.sample_coords ?? null],
    queryFn: getInitialSpectrum,
    enabled: !!info?.loaded && dataMode !== "single",
  });
  const setSampleCoords = useAppStore((s) => s.setSampleCoords);

  // In a collection x is the number of the spectrum and y is 0.
  const [x, setX] = useState(0);
  const [y, setY] = useState(0);
  const goTo = (pixel: Pixel) => {
    setX(pixel.x);
    setY(pixel.y);
  };
  // Together with the name of the sample: a moment later it would overwrite what is typed.
  useLayoutEffect(() => {
    if (sample) goTo(sample);
  }, [sample]);

  const [shown, setShown] = useState<(Pixel & { figure: PlotlyJSON }) | null>(null);
  const qc = useQueryClient();
  const anchorRef = useRef<HTMLDivElement>(null);

  // The server takes the spectrum closest to what was typed. Its answer says which one that
  // is, and from then on the fields and the title name that one.
  const showMut = useMutation({
    mutationFn: async () => {
      const pixel = await getSpectrum(x, y);
      const figure = await getSpectrumPlot({ x: pixel.x, y: pixel.y, show_processed: true });
      return { x: pixel.x, y: pixel.y, figure };
    },
    onSuccess: (result) => {
      goTo(result);
      setShown(result);
    },
  });

  const sampleMut = useMutation({
    mutationFn: () => setSample(x, y),
    onSuccess: (answer) => {
      const pixel = { x: answer.x!, y: answer.y! };
      goTo(pixel);
      setSampleCoords([pixel.x, pixel.y]);
      qc.invalidateQueries({ queryKey: ["data"] });
      qc.invalidateQueries({ queryKey: ["viz"] });
      qc.invalidateQueries({ queryKey: ["fitting"] });
    },
  });

  // Nothing to choose from.
  if (!info?.loaded || dataMode === "single") return null;

  const name = (pixel: Pixel) =>
    dataMode === "collection"
      ? spectrumText(pixel.x, info.spectrum_names)
      : `(${Number(pixel.x.toFixed(3))}, ${Number(pixel.y.toFixed(3))})`;

  return (
    <div className="space-y-2">
      <div className="eyebrow flex items-center gap-1.5">
        <MapPin className="h-3 w-3" />
        Quick viewer
      </div>

      {dataMode === "collection" ? (
        <div>
          <Label htmlFor="qv-idx" className="text-xs">Spectrum #</Label>
          <NumberInput
            id="qv-idx"
            value={x}
            onChange={setX}
            step={1}
            precision={0}
            min={info?.x_range?.[0]}
            max={info?.x_range?.[1]}
            className="h-8 text-xs"
          />
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-2">
          <div>
            <Label htmlFor="qv-x" className="text-xs">X</Label>
            <NumberInput id="qv-x" value={x} onChange={setX} step={0.1} className="h-8 text-xs" />
          </div>
          <div>
            <Label htmlFor="qv-y" className="text-xs">Y</Label>
            <NumberInput id="qv-y" value={y} onChange={setY} step={0.1} className="h-8 text-xs" />
          </div>
        </div>
      )}

      {info?.loaded && (
        <p className="text-xs text-muted-foreground">Sample: {sample ? name(sample) : "…"}</p>
      )}

      <div className="flex gap-1.5" ref={anchorRef}>
        <Button
          size="sm"
          variant="outline"
          className="flex-1 h-7 text-xs"
          onClick={() => (shown ? setShown(null) : showMut.mutate())}
          disabled={showMut.isPending}
        >
          <Eye className="h-3 w-3 mr-1" /> {shown ? "Hide" : "Show"}
        </Button>
        <Button
          size="sm"
          className="flex-1 h-7 text-xs"
          onClick={() => sampleMut.mutate()}
          disabled={sampleMut.isPending}
        >
          Use as sample
        </Button>
      </div>

      {/* Floating popover — rendered via portal so it escapes the sidebar's
          stacking context and sits above every page element. */}
      {shown && createPortal(
        <>
          <div
            onClick={() => setShown(null)}
            style={{
              position: "fixed",
              inset: 0,
              zIndex: 9998,
              background: "transparent",
            }}
          />
          <div
            className="panel slide-up"
            style={{
              position: "fixed",
              zIndex: 9999,
              width: 440,
              bottom: 16,
              left: (anchorRef.current?.getBoundingClientRect().right ?? 270) + 8,
              boxShadow: "var(--shadow-lg)",
            }}
          >
            <header>
              <h3>Spectrum {name(shown)}</h3>
              <button
                onClick={() => setShown(null)}
                className="btn icon xs ghost ml-auto"
                aria-label="Close quick viewer"
                type="button"
              >
                <X className="h-3 w-3" />
              </button>
            </header>
            <div className="panel-body" style={{ padding: 10 }}>
              <PlotlyChart figure={shown.figure} height={250} />
            </div>
          </div>
        </>,
        document.body,
      )}
    </div>
  );
}
