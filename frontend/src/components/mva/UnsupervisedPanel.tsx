import { Panel } from "@/components/ui/Panel";
import type { MvaCapabilities } from "@/api/mva";
import { useAppStore } from "@/store/appStore";
import { Fields, MethodCards, RunRow } from "./controls";
import { DECOMPOSITIONS, isMissing, isMixture } from "./methods";
import { Result } from "./Result";

export function UnsupervisedPanel({ capabilities }: { capabilities: MvaCapabilities | undefined }) {
  const { method } = useAppStore((s) => s.mva.unsupervised);
  const scaling = useAppStore((s) => s.mva.preprocessing.scaling);
  const setMva = useAppStore((s) => s.setMva);
  const { label } = DECOMPOSITIONS[method];
  return (
    <div className="space-y-4">
      <Panel bodyClassName="space-y-4">
        <p className="text-sm text-muted-foreground">
          What the spectra have in common and where they differ, found without telling the method anything about them.
        </p>
        <MethodCards methods={DECOMPOSITIONS} value={method} isMissing={(m) => isMissing(m, capabilities)}
          onChange={(chosen) => setMva({ unsupervised: { method: chosen } })} />
        <div className="grid grid-cols-3 gap-3"><Fields key={method} group={method} /></div>
        {isMixture(method) && scaling !== "none" && (
          <p className="text-xs text-muted-foreground">
            {label} does not use the scaling of the features: only the intensities themselves are a sum of pure spectra.
          </p>
        )}
        <RunRow key={method} name={method} label={`Run ${label}`} />
      </Panel>
      <Result key={method} name={method} />
    </div>
  );
}
