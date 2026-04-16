import { useQuery } from "@tanstack/react-query";
import { Database, Info, Sparkles, Play } from "lucide-react";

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
          <div
            id="data-loaded-view"
            className="motion-safe:animate-in motion-safe:fade-in motion-safe:slide-in-from-bottom-2 rounded-lg border border-green-300 dark:border-green-700 bg-green-50 dark:bg-green-950/20 p-4 flex items-center justify-between"
          >
            <div className="flex items-center gap-3">
              <div className="flex h-8 w-8 items-center justify-center rounded-full bg-green-500">
                <Info className="h-4 w-4 text-white" />
              </div>
              <div>
                <p className="font-semibold text-green-900 dark:text-green-100">
                  Data loaded — {info.num_spectra?.toLocaleString()} spectra, {info.num_points?.toLocaleString()} points
                </p>
                <p className="text-xs text-green-700 dark:text-green-300">
                  {info.shift_range
                    ? `Raman shift: ${info.shift_range[0].toFixed(0)} – ${info.shift_range[1].toFixed(0)} cm⁻¹`
                    : ""}
                </p>
              </div>
            </div>
            <a
              href="/background"
              className="inline-flex items-center gap-1.5 rounded-md bg-green-600 px-4 py-2 text-sm font-medium text-white hover:bg-green-700 transition-colors"
            >
              Next: Background
              <Play className="h-3 w-3" />
            </a>
          </div>

          <Card>
            <CardContent className="grid gap-4 pt-6 md:grid-cols-4">
              <Stat label="Data points" value={info.num_points?.toLocaleString() ?? "—"} />
              <Stat
                label="Spectra"
                value={info.num_spectra?.toLocaleString() ?? "—"}
              />
              <Stat
                label="Map size"
                value={
                  info.x_range && info.y_range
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
