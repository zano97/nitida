import { useEffect, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Download, FileSpreadsheet, Image, Loader2, Table2 } from "lucide-react";
import { toast } from "sonner";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { FigureExportButtons, toastExportError } from "@/components/charts/FigureExportButtons";
import { useHeatmapFigure } from "@/components/map/useHeatmapFigure";
import { exportData, exportFigure } from "@/api/visualization";
import { saveBlob } from "@/lib/saveFile";
import { EXPORT_PRESETS } from "@/lib/plotlyExport";
import { CsvDialectSelect } from "@/components/common/CsvDialectSelect";
import { resolveCsvDialect } from "@/lib/csvDialect";
import { useAppStore } from "@/store/appStore";

type TableExport =
  | { kind: "all"; format: "csv" | "excel" }
  | { kind: "single"; parameter: string };

export function MapExportPanel({ parameters }: { parameters: string[] }) {
  const [parameter, setParameter] = useState<string>(parameters[0] ?? "");
  // Which CSV her spreadsheet can open. "auto" reads the system locale; the
  // control below prints the resolved separator so the choice is never silent.
  const csvDialect = resolveCsvDialect(useAppStore((s) => s.csvDialect));
  // Keep the single-parameter picker valid when the list changes (new analysis,
  // custom parameter added/removed).
  useEffect(() => {
    if (!parameters.includes(parameter)) setParameter(parameters[0] ?? "");
  }, [parameters, parameter]);

  // The exact figure the 2D Heatmap tab shows (shared react-query cache entry).
  const heatmap = useHeatmapFigure(parameters[0]);

  // Every file goes through saveBlob (native Save dialog in the desktop app).
  // "cancelled" = the user closed that dialog → no toast.
  const tableMut = useMutation({
    mutationFn: async (req: TableExport) => {
      const { blob, filename } =
        req.kind === "all"
          ? await exportData(req.format, "all", undefined, csvDialect)
          : await exportData("csv", "current", req.parameter, csvDialect);
      return saveBlob(blob, filename);
    },
    onSuccess: (result, req) => {
      if (result !== "saved") return;
      toast.success(
        req.kind === "all"
          ? `All ${parameters.length} parameters saved (${req.format === "excel" ? "XLSX" : "CSV"})`
          : `${req.parameter} saved (CSV)`,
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
              XLSX: first sheet “All parameters” (same table as the CSV), then one y × x grid
              sheet per parameter. Pixels without a value are left empty.
            </p>
          </div>

          <CsvDialectSelect />

          <div className="space-y-2 border-t pt-3">
            <Label className="text-xs">Single parameter (y × x grid)</Label>
            <div className="flex gap-2">
              <div className="min-w-0 flex-1">
                <Select value={parameter} onValueChange={setParameter}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {parameters.map((p) => (
                      <SelectItem key={p} value={p}>{p}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <Button
                variant="outline"
                onClick={() => tableMut.mutate({ kind: "single", parameter })}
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
            {heatmap.parameter ? <> (<span className="font-medium">{heatmap.parameter}</span>)</> : null} —
            colorscale, range, labels and fonts included.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <FigureExportButtons
            figure={heatmap.figure}
            basename={`nitida_heatmap_${heatmap.parameter ?? "map"}`}
            options={EXPORT_PRESETS.heatmap}
            disabled={!heatmap.request || heatmap.isStale}
            exportHtml={
              heatmap.request
                ? () => exportFigure("heatmap", "html", { ...heatmap.request })
                : undefined
            }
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
