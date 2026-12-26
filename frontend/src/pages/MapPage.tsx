import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Grid3x3 } from "lucide-react";

import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { PageHead } from "@/components/ui/PageHead";
import { EmptyState } from "@/components/common/EmptyState";
import { HeatmapPanel } from "@/components/map/HeatmapPanel";
import { MapExportPanel } from "@/components/map/MapExportPanel";
import { MapSummary } from "@/components/map/MapSummary";
import { ProfileCutTool } from "@/components/map/ProfileCutTool";
import { RefitSheet } from "@/components/map/RefitSheet";
import { RunPanel } from "@/components/map/RunPanel";
import { SurfacePanel } from "@/components/map/SurfacePanel";
import { useMapResults } from "@/components/map/useMapResults";
import { getDataInfo } from "@/api/data";
import { useUiStore } from "@/store/uiStore";

export function MapPage() {
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  const { results, run } = useMapResults();
  const activeTab = useUiStore((s) => s.mapActiveTab);
  const setActiveTab = useUiStore((s) => s.setMapActiveTab);
  const [pixel, setPixel] = useState<{ x: number; y: number } | null>(null);

  if (!info?.loaded) {
    return (
      <EmptyState
        icon={Grid3x3}
        title="Load a dataset first"
        description="Map analysis requires a loaded spectroscopy map."
      />
    );
  }
  // Fitting every pixel needs pixels: spectra with x and y coordinates.
  if (info.data_mode && info.data_mode !== "map") {
    return (
      <EmptyState
        icon={Grid3x3}
        title="Map analysis not available"
        description={
          info.data_mode === "single"
            ? "Your dataset is a single spectrum. Map analysis requires 2D spatial data (x, y coordinates). You can use the Background, Crop, and Peak Fit pages instead."
            : "Your dataset is a spectrum collection without spatial coordinates. Map analysis requires 2D spatial data (x, y coordinates). You can use the Background, Crop, and Peak Fit pages for individual spectra."
        }
      />
    );
  }

  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Step 05 · Spatial"
        title="Map analysis"
        desc="Fit every spectrum of the map with the peaks and the limits of the Fit page."
      />
      <div className="grid items-start gap-5 xl:grid-cols-2">
        <RunPanel info={info} />
        <MapSummary onPixelClick={setPixel} />
      </div>

      {results && (
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsList className="grid w-full grid-cols-4">
            <TabsTrigger value="heatmap">2D Heatmap</TabsTrigger>
            <TabsTrigger value="surface">3D Surface</TabsTrigger>
            <TabsTrigger value="profile">Profile cut</TabsTrigger>
            <TabsTrigger value="export">Export</TabsTrigger>
          </TabsList>
          <TabsContent value="heatmap"><HeatmapPanel onPixelClick={setPixel} /></TabsContent>
          <TabsContent value="surface"><SurfacePanel /></TabsContent>
          <TabsContent value="profile"><ProfileCutTool /></TabsContent>
          <TabsContent value="export"><MapExportPanel /></TabsContent>
        </Tabs>
      )}

      {/* Another pixel, or another map under it, starts with a fresh sheet. */}
      {pixel && run && (
        <RefitSheet key={`${pixel.x},${pixel.y},${run.fitted_at}`} point={pixel} onClose={() => setPixel(null)} />
      )}
    </div>
  );
}
