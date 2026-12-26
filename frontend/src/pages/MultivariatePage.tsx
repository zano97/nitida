import { useLayoutEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import { Sigma } from "lucide-react";

import { PageHead } from "@/components/ui/PageHead";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { EmptyState } from "@/components/common/EmptyState";
import { ClusteringPanel } from "@/components/mva/ClusteringPanel";
import { CorrelationPanel } from "@/components/mva/CorrelationPanel";
import { FeaturePanel } from "@/components/mva/FeaturePanel";
import type { MvaSlice } from "@/components/mva/state";
import { SupervisedPanel } from "@/components/mva/SupervisedPanel";
import { UnsupervisedPanel } from "@/components/mva/UnsupervisedPanel";
import { getDataInfo } from "@/api/data";
import { getCapabilities } from "@/api/mva";
import { useAppStore } from "@/store/appStore";

export function MultivariatePage() {
  const { activeTab, data_version } = useAppStore((s) => s.mva);
  const setMva = useAppStore((s) => s.setMva);
  const matchResults = useAppStore((s) => s.matchMvaResults);
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  const { data: capabilities } = useQuery({ queryKey: ["mva", "capabilities"], queryFn: getCapabilities });

  // The server drops the results whose data change: all of them with a new background or crop, the ones of
  // the peak parameters with a new map. What was running when the program was closed has none.
  const { mva_version: version, mva_results: known } = info ?? {};
  useLayoutEffect(() => {
    if (version !== undefined && version !== data_version) matchResults(version, known ?? []);
  }, [version, known, data_version, matchResults]);

  if (!info?.loaded) {
    return (
      <EmptyState
        icon={Sigma}
        title="Load a dataset first"
        description="Multivariate analysis needs a loaded dataset to work with."
      />
    );
  }
  if (info.data_mode === "single") {
    return (
      <EmptyState
        icon={Sigma}
        title="Single spectrum loaded"
        description="Multivariate analysis compares spectra with each other. Load a map or a collection of at least 3."
      />
    );
  }

  // Nothing is asked for before it is known what there is.
  if (data_version === null) return null;
  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Step 06 · Statistics"
        title="Multivariate analysis"
        desc="Compare all the spectra at once: look for components, clusters, correlations or classes."
      />
      <FeaturePanel info={info} />
      <Tabs value={activeTab} onValueChange={(tab) => setMva({ activeTab: tab as MvaSlice["activeTab"] })}>
        <TabsList className="grid w-full grid-cols-4">
          <TabsTrigger value="unsupervised">Components</TabsTrigger>
          <TabsTrigger value="clustering">Clusters</TabsTrigger>
          <TabsTrigger value="correlation">Correlation</TabsTrigger>
          <TabsTrigger value="supervised">Classes</TabsTrigger>
        </TabsList>
        <TabsContent value="unsupervised"><UnsupervisedPanel capabilities={capabilities} /></TabsContent>
        <TabsContent value="clustering"><ClusteringPanel capabilities={capabilities} /></TabsContent>
        <TabsContent value="correlation"><CorrelationPanel /></TabsContent>
        <TabsContent value="supervised"><SupervisedPanel count={info.num_spectra ?? 0} /></TabsContent>
      </Tabs>
    </div>
  );
}
