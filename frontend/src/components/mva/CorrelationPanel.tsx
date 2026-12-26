import { useQuery } from "@tanstack/react-query";

import { getDataInfo } from "@/api/data";
import { Panel } from "@/components/ui/Panel";
import { useMapResults } from "@/components/map/useMapResults";
import { useAppStore } from "@/store/appStore";
import { Fields, RunRow, SourceSelect } from "./controls";
import { MapQuantities } from "./MapQuantities";
import { targetsOf } from "./methods";
import { Result } from "./Result";
import { useSourceProblem } from "./useJob";

export function CorrelationPanel() {
  const mva = useAppStore((s) => s.mva);
  const setMva = useAppStore((s) => s.setMva);
  const { source, targets } = mva.correlation;
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  const map = useMapResults();
  const problem = useSourceProblem(source);
  // Spectra without positions never have the parameters of a map.
  const alone = info?.data_mode === "collection";
  const tooMany = source === "features" && mva.feature.mode === "full_spectra";
  return (
    <div className="space-y-4">
      <Panel bodyClassName="space-y-4">
        <p className="text-sm text-muted-foreground">
          {alone ? "How closely the features go along with each other, over all the spectra of the file."
            : "How closely every feature goes along with other quantities of the same spectra, usually the peak parameters of the map."}
        </p>
        <div className="grid grid-cols-3 gap-3">
          <SourceSelect value={source} onChange={(picked) => setMva({ correlation: { source: picked } })} />
          <Fields group="correlation" />
        </div>
        {alone ? tooMany && (
          <p className="text-xs text-muted-foreground">Full spectra mostly have too many features for this: use bands.</p>
        ) : (
          <div className="space-y-2 rounded-md border bg-muted/20 p-3">
            <p className="text-xs font-semibold">Compare with</p>
            {map.parameters.length > 0 ? (
              <MapQuantities value={targets} onChange={(changed) => setMva({ correlation: { targets: changed } })} />
            ) : (
              <p className="text-xs text-muted-foreground">
                The parameters to compare with are the result of the map analysis, and there is none yet.
              </p>
            )}
            {!targetsOf(mva, map).length && (
              <p className="text-xs text-muted-foreground">
                Without a choice, the features are compared with each other.
                {tooMany && " Full spectra mostly have too many for this: use bands."}
              </p>
            )}
          </div>
        )}
        <RunRow name="correlation" label="Compute the correlation" problem={problem} />
      </Panel>
      <Result name="correlation" />
    </div>
  );
}
