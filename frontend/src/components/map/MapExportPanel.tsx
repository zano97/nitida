import { useMutation } from "@tanstack/react-query";
import { Download, FileSpreadsheet, Image, Loader2, Table2 } from "lucide-react";
import { toast } from "sonner";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { FigureExportButtons, toastExportError } from "@/components/charts/FigureExportButtons";
import { ParameterSelect } from "@/components/map/ParameterSelect";
import { parameterLabel } from "@/components/map/parameterNames";
import { useHeatmapFigure } from "@/components/map/useHeatmapFigure";
import { useMapResults } from "@/components/map/useMapResults";
import { exportData } from "@/api/visualization";
import { saveBlob } from "@/lib/saveFile";
import { EXPORT_PRESETS } from "@/lib/plotlyExport";
import { CsvDialectSelect } from "@/components/common/CsvDialectSelect";
import { resolveCsvDialect } from "@/lib/csvDialect";
import { useAppStore } from "@/store/appStore";

type TableExport =
  | { kind: "all"; format: "csv" | "excel" }
  | { kind: "single"; parameter: string };

export function MapExportPanel() {
  const { parameters, peakNames } = useMapResults();
  // Which CSV her spreadsheet can open. "auto" reads the system locale; the
  // control below prints the resolved separator so the choice is never silent.
  const csvDialect = resolveCsvDialect(useAppStore((s) => s.csvDialect));

  // The exact figure the 2D Heatmap tab shows (shared react-query cache entry).
  const { figure, isStale, parameter, chooseParameter } = useHeatmapFigure();

  // Every file goes through saveBlob (native Save dialog in the desktop app).
  // "cancelled" = the user closed that dialog → no toast.
  const tableMut = useMutation({
    mutationFn: async (req: TableExport) => {
      const { blob, filename } =
        req.kind === "all"
          ? await exportData(req.format, "all", undefined, csvDialect, peakNames)
          : await exportData("csv", "current", req.parameter, csvDialect);
      return saveBlob(blob, filename);
    },
    onSuccess: (result, req) => {
      if (result !== "saved") return;
      toast.success(
        req.kind === "all"
          ? `All ${parameters.length} parameters saved (${req.format === "excel" ? "XLSX" : "CSV"})`
          : `${parameterLabel(req.parameter, peakNames)} saved (CSV)`,
      );
    },
    onError: (e) => toastExportError("Data export", e),
  });
  const pending = tableMut.isPending ? tableMut.variables : undefined;
  const allPending = (format: "csv" | "excel") => pending?.kind === "all" && pending.format === format;

  return (
    <div className="grid gap-4 md:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <FileSpreadsheet className="h-4 w-4" /> Data export
          </CardTitle>
          <CardDescription>
            One file with every result: one row per map pixel (x, y), one column per fitted
            parameter, fit statistic, band ratio and custom parameter.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-2">
            <Label className="text-xs">
              Export all parameters ({parameters.length})
            </Label>
            <div className="flex flex-wrap gap-2">
              <Button
                className="flex-1"
                onClick={() => tableMut.mutate({ kind: "all", format: "csv" })}
                disabled={tableMut.isPending || parameters.length === 0}
              >
                {allPending("csv") ? (
                  <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Table2 className="mr-1.5 h-3.5 w-3.5" />
                )}
                All parameters (CSV)
              </Button>
              <Button
                className="flex-1"
                onClick={() => tableMut.mutate({ kind: "all", format: "excel" })}
                disabled={tableMut.isPending || parameters.length === 0}
              >
                {allPending("excel") ? (
                  <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
                ) : (
                  <FileSpreadsheet className="mr-1.5 h-3.5 w-3.5" />
                )}
                All parameters (XLSX)
              </Button>
            </div>
            <p className="text-xs text-muted-foreground">
              XLSX: first sheet “All parameters” (same table as the CSV), then “Fit conditions”
              (the peaks with their names, the limits, the background), then one y × x sheet per
              parameter if the pixels make a grid. Pixels without a value are left empty. In the
              tables a column is called by its peak number: peak1_pos, peak1_amp, peak1_fwhm…
            </p>
          </div>

          <CsvDialectSelect />

          <div className="space-y-2 border-t pt-3">
            <Label className="text-xs">Single parameter (y × x grid)</Label>
            <div className="flex gap-2">
              <div className="min-w-0 flex-1">
                <ParameterSelect value={parameter} onChange={chooseParameter} />
              </div>
              <Button
                variant="outline"
                onClick={() => parameter && tableMut.mutate({ kind: "single", parameter })}
                disabled={tableMut.isPending || !parameter}
              >
                {pending?.kind === "single" ? (
                  <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Download className="mr-1.5 h-3.5 w-3.5" />
                )}
                CSV
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Image className="h-4 w-4" /> Figure export
          </CardTitle>
          <CardDescription>
            Save the heatmap exactly as the 2D Heatmap tab shows it
            {parameter && <> (<span className="font-medium">{parameterLabel(parameter, peakNames)}</span>)</>} —
            colour scale, range, labels and fonts included.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <FigureExportButtons
            figure={figure}
            basename={`nitida_heatmap_${parameter ?? "map"}`}
            options={EXPORT_PRESETS.heatmap}
            disabled={!figure || isStale}
          />
          <p className="text-xs text-muted-foreground">
            The 3D surface has its own PNG / SVG buttons in the 3D Surface tab. The camera icon
            on any chart saves that chart as a PNG.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
