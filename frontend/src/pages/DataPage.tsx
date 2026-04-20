import { useQuery } from "@tanstack/react-query";
import { Sparkles } from "lucide-react";

import { PageHead } from "@/components/ui/PageHead";
import { Panel } from "@/components/ui/Panel";
import { KpiRow } from "@/components/ui/KpiRow";
import { EmptyState } from "@/components/common/EmptyState";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { LoadDataCard } from "@/components/data/LoadDataCard";

import { getDataInfo } from "@/api/data";
import { getSpectrumPlot } from "@/api/visualization";

export function DataPage() {
  const { data: info, isFetching } = useQuery({
    queryKey: ["data", "info"],
    queryFn: getDataInfo,
  });

  const { data: spectrumPlot } = useQuery({
    queryKey: ["viz", "spectrum-plot", "initial", info?.loaded],
    queryFn: () => getSpectrumPlot({ show_processed: false }),
    enabled: !!info?.loaded,
  });

  const mapSize =
    info?.data_mode === "single"
      ? "Single spectrum"
      : info?.data_mode === "collection"
        ? `Collection (${info.num_spectra ?? 0})`
        : info?.x_range && info?.y_range
          ? `${info.x_range[0].toFixed(1)} → ${info.x_range[1].toFixed(1)} × ${info.y_range[0].toFixed(1)} → ${info.y_range[1].toFixed(1)}`
          : "—";

  const shiftRange = info?.shift_range
    ? `${info.shift_range[0].toFixed(0)} – ${info.shift_range[1].toFixed(0)}`
    : "—";

  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Step 01 · Input"
        title="Data loading"
        desc="Upload a Raman spectroscopy file or paste a server path. Map, single-spectrum and collection modes are detected automatically."
      />

      <LoadDataCard />

      {info?.loaded ? (
        <div className="space-y-6 slide-up">
          <KpiRow
            kpis={[
              { label: "Data points", value: info.num_points?.toLocaleString() ?? "—" },
              { label: "Spectra", value: info.num_spectra?.toLocaleString() ?? "—" },
              { label: info.data_mode === "map" ? "Map size" : "Data type", value: mapSize, valueClassName: "text-base" },
              { label: "Shift range", value: shiftRange, unit: info?.shift_range ? "cm⁻¹" : undefined },
              { label: "Mode", value: (info.data_mode ?? "—").toString().toUpperCase(), valueClassName: "text-base" },
            ]}
          />

          <Panel
            title="Sample spectrum preview"
            sub={info.data_mode === "map" ? "SELECT SAMPLE FROM SIDEBAR" : "ACTIVE SPECTRUM"}
          >
            <PlotlyChart figure={spectrumPlot} height={440} loading={isFetching} />
          </Panel>
        </div>
      ) : (
        <EmptyState
          icon={Sparkles}
          title="No data loaded yet"
          description="Upload a file above to see the spectrum preview and enable the rest of the pipeline."
        />
      )}
    </div>
  );
}
