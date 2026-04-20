import { useEffect, useRef } from "react";
import { useQuery } from "@tanstack/react-query";
import { Sigma, ArrowRight, AlertTriangle } from "lucide-react";
import { useNavigate } from "react-router-dom";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { PageHead } from "@/components/ui/PageHead";
import { Section } from "@/components/common/Section";
import { EmptyState } from "@/components/common/EmptyState";

import { useAppStore } from "@/store/appStore";
import { getDataInfo } from "@/api/data";
import { getCapabilities } from "@/api/mva";

import { FeaturePanel } from "@/components/mva/FeaturePanel";
import { PreprocessingPanel } from "@/components/mva/PreprocessingPanel";
import { UnsupervisedPanel } from "@/components/mva/UnsupervisedPanel";
import { ClusteringPanel } from "@/components/mva/ClusteringPanel";
import { CorrelationPanel } from "@/components/mva/CorrelationPanel";
import { SupervisedPanel } from "@/components/mva/SupervisedPanel";

/**
 * Top-level Multivariate Analysis page.
 *
 * The page is gated on "background subtracted + crop applied + enough
 * spectra"; until those prerequisites are satisfied we render an informative
 * gate rather than the workbench. Once past the gate, a 6-tab workbench is
 * rendered (feature / preprocess / unsupervised / clustering / correlation /
 * supervised) with state driven off the `mva` slice of the app store.
 */
export function MultivariatePage() {
  const navigate = useNavigate();
  const activeTab = useAppStore((s) => s.mva.activeTab);
  const setActiveTab = useAppStore((s) => s.setMvaActiveTab);
  const clearRuntime = useAppStore((s) => s.clearMvaRuntime);

  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  const { data: caps } = useQuery({
    queryKey: ["mva", "capabilities"],
    queryFn: getCapabilities,
    staleTime: 60_000,
  });

  // Invalidate runtime state ONLY when the upstream preprocess signature
  // actually changes (i.e. user re-applied background / crop etc.).
  // We skip the first render so state persists across page navigations
  // within the same session.
  const mvaVersion = (info as any)?.mva_version ?? 0;
  const lastSeenVersion = useRef<number | null>(null);
  useEffect(() => {
    if (lastSeenVersion.current === null) {
      lastSeenVersion.current = mvaVersion;
      return;
    }
    if (lastSeenVersion.current !== mvaVersion) {
      lastSeenVersion.current = mvaVersion;
      clearRuntime();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mvaVersion]);

  if (!info?.loaded) {
    return (
      <EmptyState
        icon={Sigma}
        title="Load a dataset first"
        description="Multivariate analysis needs a loaded dataset to work with."
      />
    );
  }

  const prereqOk = !!info.background_subtracted && !!info.has_crop;
  const dataMode = info.data_mode ?? "map";
  if (dataMode === "single") {
    return (
      <EmptyState
        icon={Sigma}
        title="Single spectrum loaded"
        description="Multivariate analysis requires a collection or map (n ≥ 3 spectra). Load more data to enable this tab."
      />
    );
  }

  if (!prereqOk) {
    return (
      <Section title="Multivariate analysis" description="Preprocessing prerequisites are required first.">
        <Card>
          <CardHeader>
            <CardTitle className="text-base flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 text-amber-500" />
              Preprocessing required
            </CardTitle>
            <CardDescription>
              Multivariate analysis requires background subtraction and a cropped
              region. Complete these steps then return.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2">
            <div className="flex gap-2">
              {!info.background_subtracted && (
                <Button onClick={() => navigate("/background")}>
                  Go to Background <ArrowRight className="ml-1.5 h-3.5 w-3.5" />
                </Button>
              )}
              {!info.has_crop && (
                <Button onClick={() => navigate("/crop")} variant={info.background_subtracted ? "default" : "outline"}>
                  Go to Crop <ArrowRight className="ml-1.5 h-3.5 w-3.5" />
                </Button>
              )}
            </div>
          </CardContent>
        </Card>
      </Section>
    );
  }

  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Tool"
        title="Multivariate analysis"
        desc="Build a feature matrix, apply preprocessing, and run decompositions, clustering, correlation or PLS-DA on your spectra."
      />
      {/* Scope banner */}
      <Card>
        <CardContent className="py-3">
          <div className="flex flex-wrap items-center gap-x-6 gap-y-1 text-xs">
            <span><span className="text-muted-foreground">Data mode:</span> <span className="font-mono">{dataMode}</span></span>
            <span><span className="text-muted-foreground">Has fit:</span> <span className="font-mono">{info.has_fit ? "yes" : "no"}</span></span>
            <span><span className="text-muted-foreground">Has map results:</span> <span className="font-mono">{info.has_map_results ? "yes" : "no"}</span></span>
            <span className="ml-auto text-muted-foreground">
              sklearn {caps?.sklearn ?? "?"}{" "}
              · umap {caps?.umap ? "on" : "off"}{" "}
              · hdbscan {caps?.hdbscan ? "on" : "off"}{" "}
              · pymcr {caps?.pymcr ? "on" : "off"}
            </span>
          </div>
        </CardContent>
      </Card>

      <Tabs value={activeTab} onValueChange={(v) => setActiveTab(v as any)} className="mt-4">
        <TabsList className="grid w-full grid-cols-6">
          <TabsTrigger value="feature">Feature</TabsTrigger>
          <TabsTrigger value="preprocess">Preprocess</TabsTrigger>
          <TabsTrigger value="unsupervised">Unsupervised</TabsTrigger>
          <TabsTrigger value="clustering">Clustering</TabsTrigger>
          <TabsTrigger value="correlation">Correlation</TabsTrigger>
          <TabsTrigger value="supervised">PLS-DA</TabsTrigger>
        </TabsList>
        <TabsContent value="feature"><FeaturePanel dataMode={dataMode} /></TabsContent>
        <TabsContent value="preprocess"><PreprocessingPanel /></TabsContent>
        <TabsContent value="unsupervised"><UnsupervisedPanel caps={caps ?? null} dataMode={dataMode} /></TabsContent>
        <TabsContent value="clustering"><ClusteringPanel caps={caps ?? null} dataMode={dataMode} /></TabsContent>
        <TabsContent value="correlation"><CorrelationPanel /></TabsContent>
        <TabsContent value="supervised"><SupervisedPanel /></TabsContent>
      </Tabs>
    </div>
  );
}
