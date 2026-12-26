import { useAppStore } from "@/store/appStore";
import { Choice } from "./controls";
import { canNormalise, preprocessingOf, ROW_NORMS, SCALINGS } from "./methods";

/** What is done to the features before every method: first to each spectrum, then to each feature. */
export function Preprocessing() {
  const mva = useAppStore((s) => s.mva);
  const setMva = useAppStore((s) => s.setMva);
  const { row_norm, scaling } = preprocessingOf(mva);
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <div>
        <Choice label="Normalisation of every spectrum" value={row_norm} choices={ROW_NORMS}
          disabled={!canNormalise(mva)} onChange={(chosen) => setMva({ preprocessing: { row_norm: chosen } })} />
        {!canNormalise(mva) && (
          <p className="mt-1 text-xs text-muted-foreground">
            Peak parameters have different units: they cannot be normalised together.
          </p>
        )}
      </div>
      <div>
        <Choice label="Scaling of every feature" value={scaling} choices={SCALINGS}
          onChange={(chosen) => setMva({ preprocessing: { scaling: chosen } })} />
        <p className="mt-1 text-xs text-muted-foreground">
          NMF, VCA and MCR-ALS do not use the scaling, and it does not change a correlation.
        </p>
      </div>
    </div>
  );
}
