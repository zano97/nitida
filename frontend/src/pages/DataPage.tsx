import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { Upload, FolderOpen, Database, Info, Sparkles, Wifi, Play, Loader2 } from "lucide-react";
import { getHealth } from "@/api/system";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Section } from "@/components/common/Section";
import { EmptyState } from "@/components/common/EmptyState";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { NumberInput } from "@/components/common/NumberInput";
import { SliderWithValue } from "@/components/common/SliderWithValue";

import { useAppStore } from "@/store/appStore";
import { uploadFile, loadFromPath, getDataInfo, getInitialSpectrum } from "@/api/data";
import { getSpectrumPlot } from "@/api/visualization";
import type { DataFormat } from "@/types/api";
import { toast } from "sonner";

export function DataPage() {
  const qc = useQueryClient();
  const dataFormat = useAppStore((s) => s.dataFormat);
  const setDataFormat = useAppStore((s) => s.setDataFormat);
  const materialName = useAppStore((s) => s.materialName);
  const setMaterialName = useAppStore((s) => s.setMaterialName);
  const resetPipeline = useAppStore((s) => s.resetPipeline);

  const [filePath, setFilePath] = useState("");
  const [downsampleEnabled, setDownsampleEnabled] = useState(false);
  const [downsampleFactor, setDownsampleFactor] = useState(2);
  const [limitEnabled, setLimitEnabled] = useState(false);
  const [limitK, setLimitK] = useState(100);

  const { data: info, isFetching } = useQuery({
    queryKey: ["data", "info"],
    queryFn: getDataInfo,
  });

  const { data: spectrumPlot } = useQuery({
    queryKey: ["viz", "spectrum-plot", "initial", info?.loaded],
    queryFn: () => getSpectrumPlot({ show_processed: false }),
    enabled: !!info?.loaded,
  });

  const uploadMut = useMutation({
    mutationFn: async (file: File) => {
      // eslint-disable-next-line no-console
      console.log("[upload] starting:", { name: file.name, size: file.size, format: dataFormat });
      const result = await uploadFile(file, {
        data_format: dataFormat,
        max_lines: limitEnabled ? limitK * 1000 : undefined,
        downsample: downsampleEnabled ? downsampleFactor : undefined,
      });
      // eslint-disable-next-line no-console
      console.log("[upload] response:", result);
      return result;
    },
    onMutate: () => {},
    onSuccess: (r) => {
      resetPipeline();
      qc.refetchQueries({ queryKey: ["data"] });
      qc.refetchQueries({ queryKey: ["viz"] });
    },
    onError: (err: any) => {
      // eslint-disable-next-line no-console
      console.error("[upload] error:", err);
      const detail = err?.response?.data?.detail ?? err?.message ?? "Unknown error";
      toast.error(`Failed to upload file: ${detail}`, { id: "upload-toast" });
    },
  });

  const loadPathMut = useMutation({
    mutationFn: async () => {
      const trimmedPath = filePath.trim();
      if (!trimmedPath) {
        throw new Error("Please enter a file path first");
      }
      // eslint-disable-next-line no-console
      console.log("[load-path] sending:", { file_path: trimmedPath, data_format: dataFormat });
      const result = await loadFromPath({
        file_path: trimmedPath,
        data_format: dataFormat,
        max_lines: limitEnabled ? limitK * 1000 : undefined,
        downsample: downsampleEnabled ? downsampleFactor : undefined,
      });
      // eslint-disable-next-line no-console
      console.log("[load-path] response:", result);
      return result;
    },
    onMutate: () => {},
    onSuccess: (r) => {
      resetPipeline();
      qc.refetchQueries({ queryKey: ["data"] });
      qc.refetchQueries({ queryKey: ["viz"] });
    },
    onError: (err: any) => {
      // eslint-disable-next-line no-console
      console.error("[load-path] error:", err);
      const detail = err?.response?.data?.detail ?? err?.message ?? "Unknown error";
      toast.error(`Failed to load file: ${detail}`, { id: "load-path-toast" });
    },
  });

  return (
    <div className="space-y-6">
      <Section
        title="Data loading"
        description="Load a Raman spectroscopy file to start the analysis pipeline."
      >
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Info className="h-4 w-4" /> File format
            </CardTitle>
            <CardDescription>
              Pick the data layout before uploading. Both Standard and Leuven formats are supported.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <RadioGroup
              value={dataFormat}
              onValueChange={(v) => setDataFormat(v as DataFormat)}
              className="flex gap-6"
            >
              <div className="flex items-center space-x-2">
                <RadioGroupItem value="Standard" id="fmt-standard" />
                <Label htmlFor="fmt-standard" className="cursor-pointer font-normal">
                  Standard (x, y, Raman_shift, Intensity)
                </Label>
              </div>
              <div className="flex items-center space-x-2">
                <RadioGroupItem value="Leuven" id="fmt-leuven" />
                <Label htmlFor="fmt-leuven" className="cursor-pointer font-normal">
                  Leuven (Frame + positions)
                </Label>
              </div>
            </RadioGroup>
          </CardContent>
        </Card>

        <Tabs defaultValue="upload" className="w-full">
          <TabsList>
            <TabsTrigger value="upload">
              <Upload className="mr-2 h-4 w-4" /> Upload file
            </TabsTrigger>
            <TabsTrigger value="path">
              <FolderOpen className="mr-2 h-4 w-4" /> File path (large files)
            </TabsTrigger>
          </TabsList>

          <TabsContent value="upload">
            <Card>
              <CardHeader>
                <CardTitle className="text-base">Upload a file</CardTitle>
                <CardDescription>
                  Drop or select a .txt, .csv, or .dat file up to 200 MB. For larger files use
                  the "File path" tab.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div
                  className="flex min-h-[180px] cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-primary/40 bg-primary/5 px-6 py-8 text-center hover:border-primary hover:bg-primary/10 transition-all duration-200"
                  onClick={() => document.getElementById("file-input")?.click()}
                  onDragOver={(e) => { e.preventDefault(); e.currentTarget.classList.add("border-primary", "bg-primary/15", "scale-[1.01]"); }}
                  onDragLeave={(e) => { e.currentTarget.classList.remove("border-primary", "bg-primary/15", "scale-[1.01]"); }}
                  onDrop={(e) => {
                    e.preventDefault();
                    e.currentTarget.classList.remove("border-primary", "bg-primary/15", "scale-[1.01]");
                    const f = e.dataTransfer.files[0];
                    if (f) uploadMut.mutate(f);
                  }}
                >
                  <Upload className="mb-2 h-8 w-8 text-primary/60" />
                  <p className="text-sm font-medium">Drop a file here or click to browse</p>
                  <p className="mt-1 text-xs text-muted-foreground">.txt · .csv · .dat · up to 200 MB</p>
                  <input
                    id="file-input"
                    type="file"
                    accept=".txt,.csv,.dat"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) uploadMut.mutate(f);
                    }}
                  />
                </div>

                <div className="grid gap-2">
                  <Label htmlFor="material-upload">Material name (optional, for AI search)</Label>
                  <Input
                    id="material-upload"
                    placeholder="e.g., Graphene"
                    value={materialName}
                    onChange={(e) => setMaterialName(e.target.value)}
                  />
                </div>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="path">
            <Card>
              <CardHeader>
                <CardTitle className="text-base">Load from server file path</CardTitle>
                <CardDescription>
                  Use this for large files (&gt;200 MB). Provide the absolute path on the machine
                  running the backend.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid gap-2">
                  <Label htmlFor="file-path">Absolute file path</Label>
                  <Input
                    id="file-path"
                    placeholder="/path/to/raman_map.txt"
                    value={filePath}
                    onChange={(e) => setFilePath(e.target.value)}
                  />
                </div>
                <div className="grid gap-2">
                  <Label htmlFor="material-path">Material name</Label>
                  <Input
                    id="material-path"
                    placeholder="e.g., Graphene"
                    value={materialName}
                    onChange={(e) => setMaterialName(e.target.value)}
                  />
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    type="button"
                    size="lg"
                    onClick={() => {
                      // eslint-disable-next-line no-console
                      console.log("[Load file] click — filePath=", filePath, "isPending=", loadPathMut.isPending);
                      loadPathMut.mutate();
                    }}
                    disabled={!filePath.trim() || loadPathMut.isPending}
                  >
                    {loadPathMut.isPending ? (
                      <><Loader2 className="mr-2 h-4 w-4 animate-spin" /> Loading…</>
                    ) : (
                      <><Play className="mr-2 h-4 w-4" /> Load file</>
                    )}
                  </Button>
                  <Button
                    type="button"
                    variant="outline"
                    size="lg"
                    onClick={async () => {
                      try {
                        const r = await getHealth();
                      } catch (e: any) {
                        toast.error(
                          `Backend NOT reachable. Is ./run.sh running? ${e?.message ?? ""}`,
                        );
                      }
                    }}
                  >
                    <Wifi className="mr-2 h-4 w-4" />
                    Test backend
                  </Button>
                </div>
                {loadPathMut.isError && (
                  <div className="rounded-md border border-destructive/50 bg-destructive/10 p-3 text-sm text-destructive">
                    {(loadPathMut.error as any)?.response?.data?.detail ??
                      (loadPathMut.error as any)?.message ??
                      "Unknown error"}
                  </div>
                )}
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Advanced options</CardTitle>
            <CardDescription>
              Reduce memory footprint for very large maps before loading.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-6">
            <div className="space-y-3">
              <div className="flex items-center gap-3">
                <Checkbox
                  id="downsample-cb"
                  checked={downsampleEnabled}
                  onCheckedChange={(v) => setDownsampleEnabled(v === true)}
                />
                <Label htmlFor="downsample-cb" className="font-medium">
                  Downsample map (every Nth spectrum)
                </Label>
              </div>
              {downsampleEnabled && (
                <div className="pl-7">
                  <SliderWithValue
                    label="Factor"
                    value={downsampleFactor}
                    onChange={setDownsampleFactor}
                    min={2}
                    max={10}
                  />
                </div>
              )}
            </div>

            <div className="space-y-3">
              <div className="flex items-center gap-3">
                <Checkbox
                  id="limit-cb"
                  checked={limitEnabled}
                  onCheckedChange={(v) => setLimitEnabled(v === true)}
                />
                <Label htmlFor="limit-cb" className="font-medium">
                  Limit to first N thousand lines
                </Label>
              </div>
              {limitEnabled && (
                <div className="pl-7 max-w-xs">
                  <Label className="text-xs">Max lines (×1000)</Label>
                  <NumberInput value={limitK} onChange={setLimitK} min={10} max={1000} step={10} />
                </div>
              )}
            </div>
          </CardContent>
        </Card>
      </Section>

      {info?.loaded ? (
        <Section title="Loaded data">
          <div className="rounded-lg border border-green-300 dark:border-green-700 bg-green-50 dark:bg-green-950/20 p-4 flex items-center justify-between">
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
