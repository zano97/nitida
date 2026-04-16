import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Checkbox } from "@/components/ui/checkbox";
import { useAppStore } from "@/store/appStore";

/** Which preprocessing choices are incompatible with non-negativity methods. */
const NEG_PRODUCING = new Set(["mean_center", "autoscale", "pareto", "snv"]);

export function PreprocessingPanel() {
  const pre = useAppStore((s) => s.mva.preprocessing);
  const setPre = useAppStore((s) => s.setMvaPreprocessing);
  const method = useAppStore((s) => s.mva.unsupervised.method);

  const blockedForNonneg = method === "nmf" || method === "vca" || method === "mcr";
  const scalingIncompatible = blockedForNonneg && NEG_PRODUCING.has(pre.scaling);

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">2. Preprocessing</CardTitle>
        <CardDescription>
          Row-wise normalization and column-wise scaling applied before the analysis.
          Some methods (NMF, VCA, MCR-ALS) require non-negative input — incompatible
          choices are flagged below.
        </CardDescription>
      </CardHeader>
      <CardContent className="grid grid-cols-3 gap-4">
        <div>
          <Label className="text-xs">Column scaling</Label>
          <Select value={pre.scaling} onValueChange={(v) => setPre({ scaling: v as any })}>
            <SelectTrigger className={"mt-1 " + (scalingIncompatible ? "border-amber-500" : "")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="none">None</SelectItem>
              <SelectItem value="mean_center">Mean-center</SelectItem>
              <SelectItem value="autoscale">Autoscale (z-score)</SelectItem>
              <SelectItem value="pareto">Pareto scaling</SelectItem>
              <SelectItem value="snv">SNV (row)</SelectItem>
              <SelectItem value="msc">MSC (row)</SelectItem>
              <SelectItem value="vector_norm">Vector norm (row)</SelectItem>
            </SelectContent>
          </Select>
          {scalingIncompatible && (
            <p className="mt-1 text-[11px] text-amber-700 dark:text-amber-300">
              {method.toUpperCase()} requires non-negative input. Switch to 'None' or enable
              'Force non-negativity' below.
            </p>
          )}
        </div>
        <div>
          <Label className="text-xs">Row normalization</Label>
          <Select value={pre.row_norm} onValueChange={(v) => setPre({ row_norm: v as any })}>
            <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="none">None</SelectItem>
              <SelectItem value="total_area">Total area (L1)</SelectItem>
              <SelectItem value="max">Max</SelectItem>
              <SelectItem value="vector">Vector norm (L2)</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div>
          <Label className="text-xs">NaN policy</Label>
          <Select value={pre.nan_policy} onValueChange={(v) => setPre({ nan_policy: v as any })}>
            <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="drop_row">Drop rows with NaN</SelectItem>
              <SelectItem value="impute_mean">Impute with column mean</SelectItem>
              <SelectItem value="impute_median">Impute with column median</SelectItem>
              <SelectItem value="zero">Replace NaN with 0</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className="col-span-3 flex items-center gap-2">
          <Checkbox
            id="nonneg"
            checked={pre.enforce_nonneg}
            onCheckedChange={(v) => setPre({ enforce_nonneg: v === true })}
          />
          <Label htmlFor="nonneg" className="text-xs font-normal">
            Force non-negativity (shift every column by its minimum) — required for NMF/VCA/MCR
            when used with scaling that produces negatives.
          </Label>
        </div>
      </CardContent>
    </Card>
  );
}
