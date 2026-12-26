import { Checkbox } from "@/components/ui/checkbox";
import { Panel } from "@/components/ui/Panel";
import type { MvaCapabilities } from "@/api/mva";
import { useAppStore } from "@/store/appStore";
import { Choice, Fields, RunRow, SourceSelect } from "./controls";
import { CLUSTERINGS, isMissing } from "./methods";
import { Result } from "./Result";
import { useSourceProblem } from "./useJob";

export function ClusteringPanel({ capabilities }: { capabilities: MvaCapabilities | undefined }) {
  const { source, algorithm, sweep } = useAppStore((s) => s.mva.clustering);
  const setMva = useAppStore((s) => s.setMva);
  const problem = useSourceProblem(source);
  return (
    <div className="space-y-4">
      <Panel bodyClassName="space-y-4">
        <p className="text-sm text-muted-foreground">
          Groups of spectra that are alike, by their features or by the result of a method.
        </p>
        <div className="grid grid-cols-3 gap-3">
          <SourceSelect value={source} onChange={(chosen) => setMva({ clustering: { source: chosen } })} />
          <Choice label="Algorithm" value={algorithm} choices={CLUSTERINGS}
            unavailable={(a) => isMissing(a, capabilities)}
            onChange={(chosen) => setMva({ clustering: { algorithm: chosen } })} />
          {algorithm !== "hdbscan" && <Fields group="clusters" />}
          <Fields key={algorithm} group={algorithm} />
        </div>
        {algorithm !== "hdbscan" && (
          <div className="space-y-2">
            <label className="flex cursor-pointer items-center gap-2 text-xs">
              <Checkbox checked={sweep} onCheckedChange={(v) => setMva({ clustering: { sweep: v === true } })} />
              Also try other numbers of clusters and compare them
            </label>
            {sweep && <div className="grid grid-cols-3 gap-3"><Fields group="sweep" /></div>}
          </div>
        )}
        <RunRow name="clustering" label={`Run ${CLUSTERINGS[algorithm]}`} problem={problem} />
      </Panel>
      <Result name="clustering" />
    </div>
  );
}
