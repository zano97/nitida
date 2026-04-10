import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Download, FileSpreadsheet, Image, FileCode } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { exportData, exportFigure } from "@/api/visualization";
import { useAppStore } from "@/store/appStore";
import { toast } from "sonner";

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function MapExportPanel({ parameters }: { parameters: string[] }) {
  const [parameter, setParameter] = useState<string>(parameters[0] ?? "");
  const heatmapParam = useAppStore((s) => s.heatmapParameter);

  const csvMut = useMutation({
    mutationFn: async () => exportData("csv", "current", parameter),
    onSuccess: (r) => {
      downloadBlob(r.blob, r.filename);
    },
  });
  const xlsxMut = useMutation({
    mutationFn: async () => exportData("excel", "all"),
    onSuccess: (r) => {
      downloadBlob(r.blob, r.filename);
    },
  });
  const pngMut = useMutation({
    mutationFn: async () =>
      exportFigure("heatmap", "png", { parameter: heatmapParam || parameter, colorscale: "Viridis", interpolation: "None", show_grid: true, show_values: true, high_res: true, free_zoom: false }, 1920, 1440, 2),
    onSuccess: (r) => {
      downloadBlob(r.blob, r.filename);
    },
  });
  const htmlMut = useMutation({
    mutationFn: async () =>
      exportFigure("heatmap", "html", { parameter: heatmapParam || parameter, colorscale: "Viridis", interpolation: "None", show_grid: true, show_values: true, high_res: false, free_zoom: false }),
    onSuccess: (r) => {
      downloadBlob(r.blob, r.filename);
    },
  });

  return (
    <div className="grid gap-4 md:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <FileSpreadsheet className="h-4 w-4" /> Data export
          </CardTitle>
          <CardDescription>Download the fitted parameters as tabular data.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div>
            <Label className="text-xs">Parameter (for CSV)</Label>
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
          <div className="flex gap-2">
            <Button variant="outline" className="flex-1" onClick={() => csvMut.mutate()} disabled={csvMut.isPending}>
              <Download className="mr-1.5 h-3.5 w-3.5" /> CSV (single)
            </Button>
            <Button variant="outline" className="flex-1" onClick={() => xlsxMut.mutate()} disabled={xlsxMut.isPending}>
              <Download className="mr-1.5 h-3.5 w-3.5" /> XLSX (all)
            </Button>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Image className="h-4 w-4" /> Figure export
          </CardTitle>
          <CardDescription>Download the current heatmap as a publication-ready image or HTML.</CardDescription>
        </CardHeader>
        <CardContent className="flex gap-2">
          <Button variant="outline" className="flex-1" onClick={() => pngMut.mutate()} disabled={pngMut.isPending}>
            <Image className="mr-1.5 h-3.5 w-3.5" /> PNG (high-res)
          </Button>
          <Button variant="outline" className="flex-1" onClick={() => htmlMut.mutate()} disabled={htmlMut.isPending}>
            <FileCode className="mr-1.5 h-3.5 w-3.5" /> HTML
          </Button>
        </CardContent>
      </Card>
    </div>
  );
}
