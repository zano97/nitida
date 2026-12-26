import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Boxes, Upload } from "lucide-react";
import { useDropzone } from "react-dropzone";

import { getDataInfo } from "@/api/data";
import { getSpectrumPlot } from "@/api/visualization";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { LoadDataCard } from "@/components/data/LoadDataCard";
import { Button } from "@/components/ui/button";
import { KpiRow, type Kpi } from "@/components/ui/KpiRow";
import { PageHead } from "@/components/ui/PageHead";
import { Panel } from "@/components/ui/Panel";
import { isSettingsFile, readSettingsFile, useApplySettings } from "@/hooks/useApplySettings";
import { cn } from "@/lib/utils";
import { listQuery } from "@/lib/workspaces";
import { useUiStore } from "@/store/uiStore";
import { useWorkspaceStore } from "@/store/workspaceStore";
import type { DataInfoResponse } from "@/types/api";
import { fixed } from "@/utils/format";

const span = ([from, to]: [number, number]) => Number((to - from).toPrecision(4));

function facts(info: DataInfoResponse): Kpi[] {
  const spectra = info.num_spectra ?? 0;
  const kpis: Kpi[] = [{ label: "Spectra", value: spectra.toLocaleString() }];
  if (info.data_mode === "map" && info.grid && info.x_range && info.y_range) {
    kpis.push(
      { label: "Map", value: `${info.grid[0]} × ${info.grid[1]}`, unit: "pixels" },
      { label: "Area", value: `${span(info.x_range)} × ${span(info.y_range)}`, unit: "µm" },
    );
  }
  kpis.push({ label: "Points per spectrum", value: Math.round((info.num_points ?? 0) / (spectra || 1)).toLocaleString() });
  if (info.shift_range) {
    kpis.push({ label: "Raman shift", value: info.shift_range.map((v) => fixed(v, 0)).join(" – "), unit: "cm⁻¹" });
  }
  return kpis;
}

const KIND = { map: "Raman map", single: "Single spectrum", collection: "Collection of spectra" };

function LoadedData({ info, onAnother }: { info: DataInfoResponse; onAnother: () => void }) {
  const { data: spectrum, isFetching } = useQuery({
    queryKey: ["viz", "spectrum-plot", "initial"],
    queryFn: () => getSpectrumPlot({ show_processed: false }),
  });
  const kind = KIND[info.data_mode ?? "map"];
  const apply = useApplySettings();
  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    noClick: true, noKeyboard: true,
    onDrop: async ([file]) => {
      if (!file) return;
      if (isSettingsFile(file)) {                 // for the file that is loaded
        const opened = await readSettingsFile(file);
        if (opened) apply.mutate(opened);
      } else {
        useWorkspaceStore.setState({ dropped: file });
        onAnother();
      }
    },
  });
  return (
    <div {...getRootProps({ className: cn("space-y-6 rounded-xl", isDragActive && "outline outline-2 outline-offset-8 outline-[color:var(--accent)]") })}>
      <input {...getInputProps()} />
      <Panel title={info.file ?? kind} sub={info.file ? kind : info.data_format}
        right={<Button size="sm" variant="outline" onClick={onAnother}><Upload className="h-3.5 w-3.5" /> Load another file</Button>}>
        <KpiRow kpis={facts(info)} />
      </Panel>
      <Panel title="Sample spectrum" sub={info.data_mode === "single" ? undefined
        : `Pick another ${info.data_mode === "collection" ? "spectrum" : "pixel"} in the sidebar`}>
        <PlotlyChart figure={spectrum} height={440} loading={isFetching} />
      </Panel>
    </div>
  );
}

export function DataPage() {
  const { data: info, isError } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  const { data: list } = useQuery(listQuery);
  // A dropped file waits for the card that loads it.
  const [another, setAnother] = useState(() => !!useWorkspaceStore.getState().dropped);

  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Step 01 · Input"
        title="Data loading"
        desc="Load a Raman map, a single spectrum or a collection of spectra: what it is, is recognised from the file. Every file gets a workspace of its own, saved while you work."
        actions={!info?.loaded && !!list?.workspaces.length && (
          <Button variant="outline" onClick={() => useUiStore.setState({ start: true })}>
            <Boxes className="h-4 w-4" /> Open a saved analysis
          </Button>
        )}
      />
      {info?.loaded && !another ? (
        <LoadedData info={info} onAnother={() => setAnother(true)} />
      ) : (
        (info || isError) && (
          <LoadDataCard onDone={() => setAnother(false)} onCancel={info?.loaded ? () => setAnother(false) : undefined} />
        )
      )}
    </div>
  );
}
