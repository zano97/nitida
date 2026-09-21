import { useCallback, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import axios from "axios";
import {
  Play,
  Sparkles,
  ChevronDown,
  ChevronUp,
  FolderTree,
  Loader2,
  RefreshCw,
  Wifi,
  FileX,
} from "lucide-react";
import { toast } from "sonner";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Checkbox } from "@/components/ui/checkbox";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { SliderWithValue } from "@/components/common/SliderWithValue";
import { NumberInput } from "@/components/common/NumberInput";

import { useAppStore } from "@/store/appStore";
import { uploadFile, loadFromPath, clearData, getDataInfo, type FrameLayout } from "@/api/data";
import { getHealth } from "@/api/system";
import { resetDatasetQueries } from "@/lib/datasetQueries";

import { Dropzone } from "./Dropzone";
import { FilePreview } from "./FilePreview";
import { UploadProgress, type UploadPhase } from "./UploadProgress";

const ACCEPTED_EXTENSIONS = [
  // text
  ".txt", ".csv", ".dat", ".tsv", ".prn",
  // vendor binary (".0" = wildcard for OPUS numbered extensions .0/.1/…)
  ".wdf", ".wxd", ".spc", ".spa", ".ngs", ".spe", ".jdx", ".dx", ".0",
  // containers
  ".mat", ".npy", ".npz", ".h5", ".hdf5", ".nxs", ".xml",
];

/**
 * Orchestrator for the redesigned data-loading UI.
 *
 * State machine: idle → uploading → parsing → done | error
 * and a sibling mode `pathMode` where the user pastes a server path instead
 * of uploading. The mutation is the same endpoint contract the pipeline
 * already relies on — only the UI around it changes.
 */
/**
 * Did the backend answer "I could not parse this file" (HTTP 400)?
 *
 * That is the one failure that drops the session server-side, so it is the
 * one the frontend must mirror. A 404 (path not found) never touched the
 * dataset, and a network error never reached the server at all: wiping the
 * pipeline for those would throw away a perfectly good session.
 */
function isParseFailure(err: unknown): boolean {
  return (err as any)?.response?.status === 400;
}

export function LoadDataCard() {
  const qc = useQueryClient();

  // Format is auto-detected on the backend; we always send "Auto".
  const resetPipeline = useAppStore((s) => s.resetPipeline);

  // Upload state
  const [file, setFile] = useState<File | null>(null);
  const [phase, setPhase] = useState<UploadPhase | "idle">("idle");
  const [errorMessage, setErrorMessage] = useState<string>();
  const [progress, setProgress] = useState({ sent: 0, total: 0, startedAt: 0 });
  const abortRef = useRef<AbortController | null>(null);

  // Advanced options
  const [downsampleEnabled, setDownsampleEnabled] = useState(false);
  const [downsampleFactor, setDownsampleFactor] = useState(2);
  const [limitEnabled, setLimitEnabled] = useState(false);
  const [limitK, setLimitK] = useState(100);
  const [showAdvanced, setShowAdvanced] = useState(false);
  // Frame-series layout override (Renishaw / WiRE "Frame N" exports have no
  // coordinates). "auto" sends nothing; the width is kept as text so that an empty
  // box means "square map".
  const [frameLayout, setFrameLayout] = useState<FrameLayout>("auto");
  const [frameMapWidth, setFrameMapWidth] = useState("");
  const parsedMapWidth = /^\d+$/.test(frameMapWidth.trim()) ? parseInt(frameMapWidth.trim(), 10) : NaN;
  const mapWidthInvalid =
    frameLayout === "map" && frameMapWidth.trim() !== "" && !(parsedMapWidth >= 1);
  const frameSeriesOptions = {
    frame_layout: frameLayout,
    frame_map_width: frameLayout === "map" && parsedMapWidth >= 1 ? parsedMapWidth : undefined,
  };

  // Path fallback
  const [pathMode, setPathMode] = useState(false);
  const [filePath, setFilePath] = useState("");

  // Is a dataset already loaded on the backend?
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  const isLoaded = !!info?.loaded;

  // ---- Clear-session mutation ("Change file") ----
  const clearMut = useMutation({
    mutationFn: () => clearData(),
    onSuccess: () => {
      resetPipeline();
      setFile(null);
      setFilePath("");
      setPhase("idle");
      setErrorMessage(undefined);
      setProgress({ sent: 0, total: 0, startedAt: 0 });
      resetDatasetQueries(qc);
      toast.success("Session cleared — ready for a new file", { id: "clear-toast" });
    },
    onError: (err: unknown) => {
      const detail =
        (err as any)?.response?.data?.detail ?? (err as Error)?.message ?? "Unknown error";
      toast.error(`Failed to clear session: ${detail}`, { id: "clear-toast" });
    },
  });

  // ---- Upload mutation ----
  const uploadMut = useMutation({
    mutationFn: async () => {
      if (!file) throw new Error("No file selected");
      abortRef.current = new AbortController();
      return uploadFile(file, {
        data_format: "Auto",
        max_lines: limitEnabled ? limitK * 1000 : undefined,
        downsample: downsampleEnabled ? downsampleFactor : undefined,
        ...frameSeriesOptions,
        signal: abortRef.current.signal,
        onUploadProgress: (e) => {
          const total = e.total ?? file.size;
          setProgress((p) => ({ ...p, sent: e.loaded, total }));
          if (total > 0 && e.loaded >= total) {
            // All bytes flushed — the server is now parsing
            setPhase("parsing");
          }
        },
      });
    },
    onMutate: () => {
      if (!file) return;
      setPhase("uploading");
      setErrorMessage(undefined);
      setProgress({ sent: 0, total: file.size, startedAt: Date.now() });
    },
    onSuccess: (r) => {
      setPhase("done");
      resetPipeline();
      resetDatasetQueries(qc);
      const fmt = r.data_format ? ` · detected format: ${r.data_format}` : "";
      toast.success(`Loaded ${r.num_spectra.toLocaleString()} spectra${fmt}`, { id: "upload-toast" });
      // Smooth scroll to the success view once it mounts
      setTimeout(() => {
        document.getElementById("data-loaded-view")?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 100);
    },
    onError: (err: unknown) => {
      // User-initiated cancel: return silently to idle, keep the file so they can retry
      if (axios.isCancel(err) || (err as Error)?.name === "CanceledError") {
        setPhase("idle");
        setProgress({ sent: 0, total: 0, startedAt: 0 });
        return;
      }
      const detail =
        (err as any)?.response?.data?.detail ?? (err as Error)?.message ?? "Unknown error";
      setPhase("error");
      setErrorMessage(String(detail));
      // The backend dropped the session when the parse failed, so the previous
      // dataset is gone: forget it here too. Without this the Data page kept
      // showing the OLD file's KPIs and preview — and every pipeline step
      // stayed enabled — behind the red error box, so the user went on fitting
      // a file they thought they had replaced.
      if (isParseFailure(err)) {
        resetPipeline();
        resetDatasetQueries(qc);
      }
      toast.error(`Upload failed: ${detail}`, { id: "upload-toast" });
    },
  });

  // ---- Path-based load mutation ----
  const loadPathMut = useMutation({
    mutationFn: async () => {
      const trimmed = filePath.trim();
      if (!trimmed) throw new Error("Please enter a file path first");
      return loadFromPath({
        file_path: trimmed,
        data_format: "Auto",
        max_lines: limitEnabled ? limitK * 1000 : undefined,
        downsample: downsampleEnabled ? downsampleFactor : undefined,
        ...frameSeriesOptions,
      });
    },
    onSuccess: (r) => {
      resetPipeline();
      resetDatasetQueries(qc);
      const fmt = r.data_format ? ` · detected format: ${r.data_format}` : "";
      toast.success(`Loaded ${r.num_spectra.toLocaleString()} spectra from path${fmt}`, {
        id: "load-path-toast",
      });
    },
    onError: (err: unknown) => {
      const detail =
        (err as any)?.response?.data?.detail ?? (err as Error)?.message ?? "Unknown error";
      // Same reason as the upload path: a failed parse clears the session
      // server-side, so nothing stale may survive on this side either.
      if (isParseFailure(err)) {
        resetPipeline();
        resetDatasetQueries(qc);
      }
      toast.error(`Failed to load file: ${detail}`, { id: "load-path-toast" });
    },
  });

  const handleFileAccepted = useCallback((f: File) => {
    setFile(f);
    setPhase("idle");
    setErrorMessage(undefined);
  }, []);

  const handleCancel = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const handleRemoveFile = useCallback(() => {
    setFile(null);
    setPhase("idle");
    setErrorMessage(undefined);
    setProgress({ sent: 0, total: 0, startedAt: 0 });
  }, []);

  const handleRetry = useCallback(() => {
    setPhase("idle");
    setErrorMessage(undefined);
    uploadMut.mutate();
  }, [uploadMut]);

  const isActive = phase === "uploading" || phase === "parsing";
  const canSubmit = !!file && !isActive && !mapWidthInvalid;

  return (
    <Card className="motion-safe:animate-in motion-safe:fade-in motion-safe:slide-in-from-bottom-2">
      <CardHeader>
        <div className="flex items-start justify-between gap-3">
          <div className="space-y-1">
            <CardTitle className="text-base">Load a Raman dataset</CardTitle>
            <CardDescription>
              Drag &amp; drop a file or click to browse your computer. Any file size is supported.
            </CardDescription>
          </div>
          {isLoaded && (
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => clearMut.mutate()}
              disabled={clearMut.isPending}
              title="Clear the current dataset and all derived results"
            >
              {clearMut.isPending ? (
                <><Loader2 className="mr-2 h-4 w-4 animate-spin" /> Clearing…</>
              ) : (
                <><FileX className="mr-2 h-4 w-4" /> Change file</>
              )}
            </Button>
          )}
        </div>
      </CardHeader>
      <CardContent>
        <div className="grid gap-6 lg:grid-cols-5">
          {/* Left column — dropzone / preview / progress (takes 3 of 5) */}
          <div className="space-y-4 lg:col-span-3">
            {!pathMode && !file && <Dropzone onFileAccepted={handleFileAccepted} onFileRejected={(r) => toast.error(r)} accept={ACCEPTED_EXTENSIONS} state={isActive ? "uploading" : "idle"} />}

            {!pathMode && file && phase === "idle" && (
              <FilePreview file={file} onRemove={handleRemoveFile} ready />
            )}

            {!pathMode && file && (phase === "uploading" || phase === "parsing") && (
              <>
                <FilePreview file={file} disabled />
                <UploadProgress
                  bytesSent={progress.sent}
                  totalBytes={progress.total}
                  startedAt={progress.startedAt}
                  phase={phase}
                  onCancel={handleCancel}
                />
              </>
            )}

            {!pathMode && file && phase === "error" && (
              <>
                <FilePreview file={file} onRemove={handleRemoveFile} />
                <UploadProgress
                  bytesSent={progress.sent}
                  totalBytes={progress.total}
                  startedAt={progress.startedAt}
                  phase="error"
                  errorMessage={errorMessage}
                />
                <Button onClick={handleRetry} variant="outline" className="w-full">
                  <RefreshCw className="mr-2 h-4 w-4" /> Retry upload
                </Button>
              </>
            )}

            {!pathMode && file && phase === "done" && (
              <UploadProgress
                bytesSent={progress.total}
                totalBytes={progress.total}
                startedAt={progress.startedAt}
                phase="done"
              />
            )}

            {pathMode && (
              <div className="space-y-3 rounded-xl border bg-muted/20 p-4">
                <div className="grid gap-2">
                  <Label htmlFor="file-path" className="flex items-center gap-2">
                    <FolderTree className="h-4 w-4" /> Absolute path on the backend machine
                  </Label>
                  <Input
                    id="file-path"
                    placeholder="/path/to/raman_map.txt"
                    value={filePath}
                    onChange={(e) => setFilePath(e.target.value)}
                    className="font-mono text-sm"
                  />
                  <p className="text-xs text-muted-foreground">
                    Use this when the file already lives on the machine running the backend —
                    skips the network copy.
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={async () => {
                      try {
                        await getHealth();
                        toast.success("Backend reachable");
                      } catch (e: any) {
                        toast.error(`Backend not reachable: ${e?.message ?? ""}`);
                      }
                    }}
                  >
                    <Wifi className="mr-2 h-3 w-3" /> Test backend
                  </Button>
                </div>
              </div>
            )}

            {/* Action row */}
            <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
              <button
                type="button"
                onClick={() => {
                  setPathMode((m) => !m);
                  setFile(null);
                  setPhase("idle");
                }}
                className="text-xs text-muted-foreground underline-offset-4 transition-colors hover:text-primary hover:underline"
              >
                {pathMode ? "← Back to drag & drop" : "Load from a server path instead"}
              </button>

              {pathMode ? (
                <Button
                  size="lg"
                  onClick={() => loadPathMut.mutate()}
                  disabled={!filePath.trim() || loadPathMut.isPending || mapWidthInvalid}
                >
                  {loadPathMut.isPending ? (
                    <><Loader2 className="mr-2 h-4 w-4 animate-spin" /> Loading…</>
                  ) : (
                    <><Play className="mr-2 h-4 w-4" /> Load from path</>
                  )}
                </Button>
              ) : (
                <Button
                  size="lg"
                  disabled={!canSubmit}
                  onClick={() => uploadMut.mutate()}
                  className="min-w-[140px]"
                >
                  {phase === "uploading" ? (
                    <><Loader2 className="mr-2 h-4 w-4 animate-spin" /> Uploading…</>
                  ) : phase === "parsing" ? (
                    <><Loader2 className="mr-2 h-4 w-4 animate-spin" /> Parsing…</>
                  ) : (
                    <><Play className="mr-2 h-4 w-4" /> Load file</>
                  )}
                </Button>
              )}
            </div>
          </div>

          {/* Right column — options */}
          <div className="space-y-5 lg:col-span-2">
            <div className="space-y-2">
              <Label className="flex items-center gap-2 text-sm font-medium">
                <Sparkles className="h-3.5 w-3.5" /> Data format
              </Label>
              <div className="rounded-lg border border-primary/30 bg-primary/5 p-3">
                <p className="text-sm font-medium">Auto-detected</p>
                <p className="mt-1 text-xs text-muted-foreground">
                  Vendor files are recognized from their content: Renishaw <span className="font-mono">.wdf/.wxd</span>,
                  Bruker OPUS <span className="font-mono">.0/.1</span>, Thermo <span className="font-mono">.spc/.spa</span>,
                  Horiba <span className="font-mono">.ngs</span>, Princeton <span className="font-mono">.spe</span>,
                  JCAMP-DX, MATLAB <span className="font-mono">.mat</span> (incl. WITec export), NumPy, HDF5/NeXus —
                  plus text layouts: Standard (<span className="font-mono">x, y, shift, intensity</span>), Leuven,
                  and single/indexed/multi-block columns.
                </p>
              </div>
            </div>

            <div className="space-y-3">
              <button
                type="button"
                onClick={() => setShowAdvanced((s) => !s)}
                className="flex w-full items-center justify-between rounded-md border px-3 py-2 text-sm font-medium transition-colors hover:bg-accent/50"
                aria-expanded={showAdvanced}
              >
                <span>Advanced options</span>
                {showAdvanced ? (
                  <ChevronUp className="h-4 w-4" />
                ) : (
                  <ChevronDown className="h-4 w-4" />
                )}
              </button>

              {showAdvanced && (
                <div className="space-y-4 rounded-lg border bg-muted/20 p-3 motion-safe:animate-in motion-safe:fade-in">
                  <div className="space-y-2">
                    <div className="flex items-center gap-2">
                      <Checkbox
                        id="downsample-cb"
                        checked={downsampleEnabled}
                        onCheckedChange={(v) => setDownsampleEnabled(v === true)}
                      />
                      <Label htmlFor="downsample-cb" className="text-sm font-medium">
                        Downsample
                      </Label>
                    </div>
                    {downsampleEnabled && (
                      <div className="pl-6">
                        <SliderWithValue
                          label="Every Nth spectrum"
                          value={downsampleFactor}
                          onChange={setDownsampleFactor}
                          min={2}
                          max={10}
                        />
                      </div>
                    )}
                  </div>

                  <div className="space-y-2">
                    <div className="flex items-center gap-2">
                      <Checkbox
                        id="limit-cb"
                        checked={limitEnabled}
                        onCheckedChange={(v) => setLimitEnabled(v === true)}
                      />
                      <Label htmlFor="limit-cb" className="text-sm font-medium">
                        Limit lines read
                      </Label>
                    </div>
                    {limitEnabled && (
                      <div className="space-y-1 pl-6">
                        <Label className="text-xs text-muted-foreground">Max lines (×1000)</Label>
                        <NumberInput
                          value={limitK}
                          onChange={setLimitK}
                          min={10}
                          max={1000}
                          step={10}
                        />
                      </div>
                    )}
                  </div>

                  <div className="space-y-2">
                    <Label htmlFor="frame-layout" className="text-sm font-medium">
                      Frame-series layout
                    </Label>
                    <Select value={frameLayout} onValueChange={(v) => setFrameLayout(v as FrameLayout)}>
                      <SelectTrigger id="frame-layout" className="h-9">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="auto">Auto</SelectItem>
                        <SelectItem value="collection">Spectrum collection</SelectItem>
                        <SelectItem value="map">Map</SelectItem>
                      </SelectContent>
                    </Select>
                    {frameLayout === "map" && (
                      <div className="space-y-1 pl-6">
                        <Label htmlFor="frame-map-width" className="text-xs text-muted-foreground">
                          Map width (columns)
                        </Label>
                        <Input
                          id="frame-map-width"
                          type="number"
                          inputMode="numeric"
                          min={1}
                          step={1}
                          placeholder="empty = square"
                          value={frameMapWidth}
                          onChange={(e) => setFrameMapWidth(e.target.value)}
                          aria-invalid={mapWidthInvalid}
                        />
                        {mapWidthInvalid && (
                          <p className="text-xs text-destructive">
                            Enter a whole number of columns (1 or more), or leave it empty for a square map.
                          </p>
                        )}
                      </div>
                    )}
                    <p className="text-xs text-muted-foreground">
                      For Renishaw / WiRE <span className="font-mono">Frame N</span> text exports, which carry
                      no coordinates. <span className="font-medium">Auto</span> lays a perfect-square frame count
                      (≥ 4×4) out as a square map; choose <span className="font-medium">Map</span> + width for
                      rectangular maps, or <span className="font-medium">Spectrum collection</span> for time
                      series. Ignored for every other file.
                    </p>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
