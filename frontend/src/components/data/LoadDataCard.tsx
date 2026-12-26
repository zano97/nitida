import { useEffect, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import axios from "axios";
import { useNavigate } from "react-router-dom";
import {
  Play,
  Sparkles,
  ChevronDown,
  ChevronUp,
  FileJson,
  FolderTree,
  Loader2,
  RefreshCw,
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
import { processingOf, usePresetStore } from "@/store/presetStore";
import { reasonOf } from "@/api/client";
import { uploadFile, loadFromPath, type FrameLayout } from "@/api/data";
import { isSettingsFile, readSettingsFile, useApplySettings, type NamedSettings } from "@/hooks/useApplySettings";
import { loadIntoWorkspace } from "@/lib/workspaces";
import { useWorkspaceStore } from "@/store/workspaceStore";

import { Dropzone, problemOf } from "./Dropzone";
import { FilePreview } from "./FilePreview";
import { UploadProgress } from "./UploadProgress";

const ACCEPTED_EXTENSIONS = [
  // text
  ".txt", ".csv", ".dat", ".tsv", ".prn",
  // vendor binary (".0" = wildcard for OPUS numbered extensions .0/.1/…)
  ".wdf", ".wxd", ".spc", ".spa", ".ngs", ".spe", ".jdx", ".dx", ".0",
  // containers
  ".mat", ".npy", ".npz", ".h5", ".hdf5", ".nxs", ".xml",
  // a settings file: applied, not loaded as data
  ".json",
];

/**
 * Choose a file, or type its path, and it is loaded. A settings file is applied instead.
 * `onDone`: the file is in. `onCancel`: back to the one that is loaded already.
 */
export function LoadDataCard({ onDone, onCancel }: { onDone?: () => void; onCancel?: () => void }) {
  const navigate = useNavigate();
  const hydrateSettings = useAppStore((s) => s.hydrateSettings);
  const apply = useApplySettings();

  const [file, setFile] = useState<File | null>(null);
  /** Settings dropped here while another file is loaded: they are for the next one, not for that. */
  const [waiting, setWaiting] = useState<NamedSettings | null>(null);
  const [sent, setSent] = useState({ bytes: 0, total: 0, startedAt: 0 });
  const abortRef = useRef<AbortController | null>(null);

  // Advanced options
  const [downsampleEnabled, setDownsampleEnabled] = useState(false);
  const [downsampleFactor, setDownsampleFactor] = useState(2);
  const [limitEnabled, setLimitEnabled] = useState(false);
  const [limitK, setLimitK] = useState(100);
  const [showAdvanced, setShowAdvanced] = useState(false);
  // Layout of the spectra of a file without coordinates. "auto" sends nothing; the
  // width is kept as text so that an empty box means "square map".
  const [frameLayout, setFrameLayout] = useState<FrameLayout>("auto");
  const [frameMapWidth, setFrameMapWidth] = useState("");
  const parsedMapWidth = /^\d+$/.test(frameMapWidth.trim()) ? parseInt(frameMapWidth.trim(), 10) : NaN;
  const mapWidthInvalid =
    frameLayout === "map" && frameMapWidth.trim() !== "" && !(parsedMapWidth >= 1);
  const frameSeriesOptions = {
    frame_layout: frameLayout,
    frame_map_width: frameLayout === "map" && parsedMapWidth >= 1 ? parsedMapWidth : undefined,
  };

  const [pathMode, setPathMode] = useState(false);
  const [filePath, setFilePath] = useState("");

  /** The user went on to another page while the file was being read. */
  const gone = useRef(false);
  useEffect(() => {
    gone.current = false;
    return () => { gone.current = true; };
  }, []);

  const loadMut = useMutation({
    /** Without a file: the one at the typed path. */
    mutationFn: (chosen: File | null) =>
      loadIntoWorkspace((session) => {
        // The format is always recognised from the content.
        const options = {
          data_format: "Auto" as const,
          max_lines: limitEnabled ? limitK * 1000 : undefined,
          downsample: downsampleEnabled ? downsampleFactor : undefined,
          ...frameSeriesOptions,
        };
        if (!chosen) return loadFromPath({ file_path: filePath.trim(), ...options }, session);
        abortRef.current = new AbortController();
        setSent({ bytes: 0, total: chosen.size, startedAt: Date.now() });
        return uploadFile(chosen, {
          ...options,
          session,
          signal: abortRef.current.signal,
          onUploadProgress: (e) => setSent((s) => ({ ...s, bytes: e.loaded, total: e.total ?? s.total })),
        });
      }, navigate),
    onSuccess: (r) => {
      if (r.applied_settings) hydrateSettings(r.applied_settings);
      const { lastUsed } = usePresetStore.getState();
      const spectra = r.num_spectra === 1 ? "1 spectrum" : `${r.num_spectra.toLocaleString()} spectra`;
      // Plain columns of text need no name.
      const format = r.data_format && !["Standard", "Custom"].includes(r.data_format) ? ` · ${r.data_format}` : "";
      const applied = r.applied_settings ? processingOf(r.applied_settings).join(", ") : "";
      toast.success(`Loaded ${spectra}${format}`, {
        id: "loaded",
        ...(r.applied_settings
          ? applied ? { description: `Prepared as in the settings you opened: ${applied}.` } : {}
          : lastUsed && !waiting
            ? {
                description: `Last analysis: ${lastUsed.summary}`,
                action: {
                  label: "Repeat it",
                  onClick: () => apply.mutate({ settings: lastUsed.settings, name: lastUsed.name }),
                },
                duration: 12_000,
              }
            : {}),
      });
      if (waiting) apply.mutate(waiting);
      onDone?.();
    },
    onError: (e, chosen) => {
      // The card says it next to the file.
      if (!gone.current || axios.isCancel(e)) return;
      toast.error(`“${chosen?.name ?? filePath.trim()}” could not be loaded`, { description: reasonOf(e), duration: 15_000 });
    },
  });
  // Cancelled by the user: the file is still there to try again.
  const failed = loadMut.isError && !axios.isCancel(loadMut.error);
  const reading = loadMut.isPending && (pathMode || (sent.total > 0 && sent.bytes >= sent.total));
  const canLoad = !loadMut.isPending && !mapWidthInvalid && !!(pathMode ? filePath.trim() : file);

  const choose = async (f: File) => {
    if (isSettingsFile(f)) {
      const opened = await readSettingsFile(f);
      // With no file loaded the server keeps them for the next one, and the pages show them.
      if (opened) onCancel ? setWaiting(opened) : apply.mutate(opened);
      return;
    }
    setFile(f);
    if (mapWidthInvalid) loadMut.reset();     // it is loaded once that is a number
    else loadMut.mutate(f);
  };
  // Dropped on a page that had only its name to go by.
  useEffect(() => {
    const { dropped } = useWorkspaceStore.getState();
    if (!dropped) return;
    useWorkspaceStore.setState({ dropped: null });
    const problem = problemOf(dropped.name, ACCEPTED_EXTENSIONS);
    if (problem) toast.error(problem);
    else void choose(dropped);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const goBack = () => {
    if (waiting) {
      toast(`The settings “${waiting.name}” were not used`, {
        duration: 10_000, action: { label: "Use them on this file", onClick: () => apply.mutate(waiting) },
      });
    }
    onCancel?.();
  };
  const removeFile = () => {
    setFile(null);
    loadMut.reset();
  };

  return (
    <Card className="motion-safe:animate-in motion-safe:fade-in motion-safe:slide-in-from-bottom-2">
      <CardHeader>
        <div className="flex items-start justify-between gap-3">
          <div className="space-y-1">
            <CardTitle className="text-base">Load a Raman dataset</CardTitle>
            <CardDescription>
              Drop a file or click to browse your computer: it is loaded at once. If you have a Nitida
              settings file (.json), drop it first: it is used for the file you load next.
            </CardDescription>
          </div>
          {onCancel && (
            <Button type="button" variant="outline" size="sm" onClick={goBack} disabled={loadMut.isPending}>
              Back to the loaded file
            </Button>
          )}
        </div>
      </CardHeader>
      <CardContent>
        <div className="grid gap-6 lg:grid-cols-5">
          {/* Left column — dropzone / preview / progress (takes 3 of 5) */}
          <div className="space-y-4 lg:col-span-3">
            {waiting && (
              <div className="flex items-center gap-2 rounded-lg border border-primary/30 bg-primary/5 px-3 py-2 text-sm">
                <FileJson className="h-4 w-4 shrink-0" />
                <span className="min-w-0 flex-1">The settings “{waiting.name}” will be used for the file you load now.</span>
                <Button type="button" variant="ghost" size="xs" onClick={() => setWaiting(null)} disabled={loadMut.isPending}>
                  Leave them out
                </Button>
              </div>
            )}
            {!pathMode && !file && (
              <Dropzone onFileAccepted={choose} onFileRejected={(r) => toast.error(r)} accept={ACCEPTED_EXTENSIONS} />
            )}

            {!pathMode && file && (
              <>
                <FilePreview file={file} onRemove={removeFile} disabled={loadMut.isPending} ready={!failed} />
                {(loadMut.isPending || failed) && (
                  <UploadProgress
                    bytesSent={sent.bytes}
                    totalBytes={sent.total}
                    startedAt={sent.startedAt}
                    phase={failed ? "error" : reading ? "parsing" : "uploading"}
                    errorMessage={failed ? reasonOf(loadMut.error) : undefined}
                    onCancel={() => abortRef.current?.abort()}
                  />
                )}
              </>
            )}

            {pathMode && (
              <div className="space-y-2 rounded-xl border bg-muted/20 p-4">
                <Label htmlFor="file-path" className="flex items-center gap-2">
                  <FolderTree className="h-4 w-4" /> Path of the file on this computer
                </Label>
                <Input autoFocus
                  id="file-path"
                  placeholder="/path/to/raman_map.txt"
                  value={filePath}
                  onChange={(e) => setFilePath(e.target.value)}
                  onKeyDown={(e) => { if (e.key === "Enter" && canLoad) loadMut.mutate(null); }}
                  className="font-mono text-sm"
                />
                <p className="text-xs text-muted-foreground">
                  For files over 2 GB: it is read where it is, without making a copy first.
                </p>
                {failed && <p className="text-xs text-destructive" role="alert">{reasonOf(loadMut.error)}</p>}
              </div>
            )}

            {/* Action row */}
            <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
              <button
                type="button"
                disabled={loadMut.isPending}
                onClick={() => {
                  setPathMode((m) => !m);
                  removeFile();
                }}
                className="text-xs text-muted-foreground underline-offset-4 transition-colors hover:text-primary hover:underline"
              >
                {pathMode ? "← Back to drag & drop" : "Type the path of the file instead"}
              </button>
              {(pathMode || file) && (
                <Button
                  size="lg"
                  className="min-w-[140px]"
                  disabled={!canLoad}
                  onClick={() => loadMut.mutate(pathMode ? null : file)}
                >
                  {loadMut.isPending ? (
                    <><Loader2 className="mr-2 h-4 w-4 animate-spin" /> {reading ? "Reading…" : "Sending…"}</>
                  ) : failed ? (
                    <><RefreshCw className="mr-2 h-4 w-4" /> Try again</>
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
                  Files of the instruments are recognised from their content: Renishaw <span className="font-mono">.wdf/.wxd</span>,
                  Bruker OPUS <span className="font-mono">.0/.1</span>, Thermo <span className="font-mono">.spc/.spa</span>,
                  Horiba <span className="font-mono">.ngs</span>, Princeton <span className="font-mono">.spe</span>,
                  JCAMP-DX, MATLAB <span className="font-mono">.mat</span> (also from WITec), NumPy, HDF5/NeXus.
                </p>
                <p className="mt-1 text-xs text-muted-foreground">
                  Text files: one or more spectra (<span className="font-mono">shift, intensity</span>), a map
                  (<span className="font-mono">x, y, shift, intensity</span> or WiRE frames), or a table with a spectrum
                  per column (Excel, Origin, WITec) or per row (LabSpec).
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
                      Layout of the spectra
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
                      For files that do not say where a spectrum was measured: Renishaw / WiRE{" "}
                      <span className="font-mono">Frame N</span> exports and tables with one spectrum per column.{" "}
                      <span className="font-medium">Auto</span> makes a square map of a perfect-square number of
                      frames (≥&nbsp;4×4) and a collection of everything else; choose{" "}
                      <span className="font-medium">Map</span> + width for rectangular maps, or{" "}
                      <span className="font-medium">Spectrum collection</span> for time series. Ignored for every
                      other file.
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
