import type { RefObject } from "react";
import axios from "axios";
import { useMutation } from "@tanstack/react-query";
import { Image, PenTool, FileCode, Loader2 } from "lucide-react";
import { toast } from "sonner";

import { exportFigure } from "@/api/visualization";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { saveBlob } from "@/lib/saveFile";
import {
  figureToBlob,
  withViewState,
  type FigureExportOptions,
  type FigureImageFormat,
  type PlotlyGraphDivLike,
} from "@/lib/plotlyExport";
import type { PlotlyJSON } from "@/types/api";

/** API errors are already toasted by the axios interceptor (src/api/client.ts);
 *  report only what it cannot see: render, Save-dialog and file-write failures. */
export function toastExportError(what: string, e: unknown) {
  if (axios.isAxiosError(e) && e.response) return;
  toast.error(`${what} failed: ${e instanceof Error ? e.message : String(e)}`);
}

type ExportKind = FigureImageFormat | "html";

interface FigureExportButtonsProps {
  /** The RAW figure JSON on screen (backend figure + page edits), not the themed layout. */
  figure: PlotlyJSON | null | undefined;
  /** File name without extension, e.g. "nitida_heatmap_peak1_pos". */
  basename: string;
  /** Image size — one of EXPORT_PRESETS. */
  options?: FigureExportOptions;
  /** Live graph div of the chart (PlotlyChart `graphDivRef`): carries a mouse-rotated
   *  3D camera / zoomed axes into the image. */
  graphDivRef?: RefObject<PlotlyGraphDivLike | null>;
  /** e.g. while the figure for new options is still loading */
  disabled?: boolean;
  className?: string;
}

/**
 * PNG / SVG / HTML buttons for a Plotly figure, as it is on the screen.
 *
 * Every file goes through the native Save dialog (`saveBlob`). A dismissed dialog
 * ("cancelled") is a no-op: no toast.
 */
export function FigureExportButtons({
  figure,
  basename,
  options,
  graphDivRef,
  disabled,
  className,
}: FigureExportButtonsProps) {
  const mut = useMutation({
    mutationFn: async (kind: ExportKind) => {
      if (!figure) throw new Error("the figure is not ready yet");
      const shown = withViewState(figure, graphDivRef?.current);
      const blob = kind === "html" ? (await exportFigure(shown)).blob : await figureToBlob(shown, kind, options);
      return saveBlob(blob, `${basename}.${kind}`);
    },
    onSuccess: (result, kind) => {
      if (result === "saved") toast.success(`Figure saved (${kind.toUpperCase()})`);
    },
    onError: (e) => toastExportError("Figure export", e),
  });

  const busy = (kind: ExportKind) => mut.isPending && mut.variables === kind;
  const off = disabled || !figure || mut.isPending;

  return (
    <div className={cn("flex flex-wrap gap-2", className)}>
      <Button variant="outline" className="flex-1" disabled={off} onClick={() => mut.mutate("png")}>
        {busy("png") ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> : <Image className="mr-1.5 h-3.5 w-3.5" />}
        PNG (high-res)
      </Button>
      <Button
        variant="outline"
        className="flex-1"
        disabled={off}
        onClick={() => mut.mutate("svg")}
        title="Vector image — scales without loss, editable in Inkscape / Illustrator"
      >
        {busy("svg") ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> : <PenTool className="mr-1.5 h-3.5 w-3.5" />}
        SVG (vector)
      </Button>
      <Button
        variant="outline"
        className="flex-1"
        disabled={off}
        onClick={() => mut.mutate("html")}
        title="Interactive page — opens in any browser"
      >
        {busy("html") ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> : <FileCode className="mr-1.5 h-3.5 w-3.5" />}
        HTML
      </Button>
    </div>
  );
}
