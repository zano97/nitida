import { useState, useRef } from "react";
import { createPortal } from "react-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Eye, MapPin, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { getSpectrumPlot } from "@/api/visualization";
import { getDataInfo, setSample } from "@/api/data";
import { useAppStore } from "@/store/appStore";
import type { PlotlyJSON } from "@/types/api";

export function QuickSpectrumViewer() {
  const { data: info } = useQuery({
    queryKey: ["data", "info"],
    queryFn: getDataInfo,
    staleTime: 10_000,
  });

  const dataMode = info?.data_mode ?? "map";
  const numSpectra = info?.num_spectra ?? 0;

  const sampleCoords = useAppStore((s) => s.sampleCoords);
  const setSampleCoords = useAppStore((s) => s.setSampleCoords);
  const [x, setX] = useState<number>(sampleCoords?.[0] ?? 0);
  const [y, setY] = useState<number>(sampleCoords?.[1] ?? 0);
  const [spectrumIndex, setSpectrumIndex] = useState<number>(0);
  const [expanded, setExpanded] = useState(false);
  const [previewPlot, setPreviewPlot] = useState<PlotlyJSON | null>(null);
  const qc = useQueryClient();
  const anchorRef = useRef<HTMLDivElement>(null);

  // For collection mode, x = spectrum index, y = 0
  const effectiveX = dataMode === "collection" ? spectrumIndex : x;
  const effectiveY = dataMode === "collection" ? 0 : y;

  const showMut = useMutation({
    mutationFn: () => getSpectrumPlot({ x: effectiveX, y: effectiveY, show_processed: true }),
    onSuccess: (data) => {
      setPreviewPlot(data);
      setExpanded(true);
    },
  });

  const sampleMut = useMutation({
    mutationFn: () => setSample(effectiveX, effectiveY),
    onSuccess: () => {
      setSampleCoords([effectiveX, effectiveY]);
      qc.invalidateQueries({ queryKey: ["data"] });
      qc.invalidateQueries({ queryKey: ["viz", "spectrum-plot"] });
    },
  });

  // For single spectrum mode, hide the viewer entirely
  if (dataMode === "single") {
    return null;
  }

  const popoverLabel =
    dataMode === "collection"
      ? `Spectrum #${spectrumIndex}`
      : `Spectrum at (${x.toFixed(1)}, ${y.toFixed(1)})`;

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
            value={spectrumIndex}
            onChange={setSpectrumIndex}
            step={1}
            precision={0}
            min={0}
            max={Math.max(0, numSpectra - 1)}
            className="h-8 text-xs"
          />
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-2">
          <div>
            <Label htmlFor="qv-x" className="text-xs">X</Label>
            <NumberInput id="qv-x" value={x} onChange={setX} step={0.1} precision={1} className="h-8 text-xs" />
          </div>
          <div>
            <Label htmlFor="qv-y" className="text-xs">Y</Label>
            <NumberInput id="qv-y" value={y} onChange={setY} step={0.1} precision={1} className="h-8 text-xs" />
          </div>
        </div>
      )}

      <div className="flex gap-1.5" ref={anchorRef}>
        <Button
          size="sm"
          variant="outline"
          className="flex-1 h-7 text-xs"
          onClick={() => {
            if (expanded) setExpanded(false);
            else showMut.mutate();
          }}
          disabled={showMut.isPending}
        >
          <Eye className="h-3 w-3 mr-1" /> {expanded ? "Hide" : "Show"}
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
      {expanded && previewPlot && createPortal(
        <>
          <div
            onClick={() => setExpanded(false)}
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
              <h3>{popoverLabel}</h3>
              <button
                onClick={() => setExpanded(false)}
                className="btn icon xs ghost ml-auto"
                aria-label="Close quick viewer"
                type="button"
              >
                <X className="h-3 w-3" />
              </button>
            </header>
            <div className="panel-body" style={{ padding: 10 }}>
              <PlotlyChart figure={previewPlot} height={250} />
            </div>
          </div>
        </>,
        document.body,
      )}
    </div>
  );
}
