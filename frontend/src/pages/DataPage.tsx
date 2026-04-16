import { useQuery } from "@tanstack/react-query";
import { Database, Sparkles } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Section } from "@/components/common/Section";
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

  return (
    <div className="space-y-6">
      <Section
        title="Data loading"
        description="Load a Raman spectroscopy file to start the analysis pipeline."
      >
        <LoadDataCard />
      </Section>

      {info?.loaded ? (
        <Section title="Loaded data" className="scroll-mt-4">
          <Card>
            <CardContent className="grid gap-4 pt-6 md:grid-cols-4">
              <Stat label="Data points" value={info.num_points?.toLocaleString() ?? "—"} />
              <Stat
                label="Spectra"
                value={info.num_spectra?.toLocaleString() ?? "—"}
              />
              <Stat
                label={info.data_mode === "map" ? "Map size" : "Data type"}
                value={
                  info.data_mode === "single"
                    ? "Single spectrum"
                    : info.data_mode === "collection"
                      ? `Collection (${info.num_spectra ?? 0} spectra)`
                      : info.x_range && info.y_range
                        ? `${info.x_range[0].toFixed(1)} → ${info.x_range[1].toFixed(1)} × ${info.y_range[0].toFixed(
                            1,
                          )} → ${info.y_range[1].toFixed(1)}`
                        : "—"
                }
              />
              <Stat
                label="Raman shift range"
                value={
                  info.shift_range
                    ? `${info.shift_range[0].toFixed(0)} – ${info.shift_range[1].toFixed(0)} cm⁻¹`
                    : "—"
                }
              />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Database className="h-4 w-4" /> Sample spectrum preview
              </CardTitle>
              <CardDescription>
                Pick a sample point from the sidebar quick viewer to use it for single-spectrum
                fitting.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <PlotlyChart figure={spectrumPlot} height={440} loading={isFetching} />
            </CardContent>
          </Card>
        </Section>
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

function Stat({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div>
      <p className="text-xs uppercase tracking-wide text-muted-foreground">{label}</p>
      <p className="mt-1 font-mono text-lg font-semibold">{value}</p>
    </div>
  );
}
