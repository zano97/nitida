import { Checkbox } from "@/components/ui/checkbox";
import { Panel } from "@/components/ui/Panel";
import { useAppStore } from "@/store/appStore";
import { ClassWizard } from "./ClassWizard";
import { Fields, MethodCards, RunRow } from "./controls";
import { CLASSIFIERS } from "./methods";
import { Result } from "./Result";

export function SupervisedPanel({ count }: { count: number }) {
  const { method, classes, permutation } = useAppStore((s) => s.mva.supervised);
  const setMva = useAppStore((s) => s.setMva);
  return (
    <div className="space-y-4">
      <Panel bodyClassName="space-y-5">
        <p className="text-sm text-muted-foreground">
          Learns from spectra whose class you know, and tells how often it is right for spectra that it has not seen.
        </p>
        <MethodCards methods={CLASSIFIERS} value={method} onChange={(chosen) => setMva({ supervised: { method: chosen } })} />
        <div className="grid grid-cols-3 gap-3"><Fields key={method} group={method} /></div>
        <ClassWizard count={count} />
        <div className="space-y-2">
          <div className="grid grid-cols-3 gap-3">
            <Fields group="validation" />
            {permutation && <Fields group="permutation" />}
          </div>
          <label className="flex cursor-pointer items-center gap-2 text-xs">
            <Checkbox checked={permutation} onCheckedChange={(v) => setMva({ supervised: { permutation: v === true } })} />
            Permutation test: how often shuffled classes give a result as good as this one
          </label>
        </div>
        <RunRow name="supervised" label={`Run ${CLASSIFIERS[method].label}`}
          problem={classes.length < 2 ? "Add at least two classes." : undefined} />
      </Panel>
      <Result name="supervised" />
    </div>
  );
}
