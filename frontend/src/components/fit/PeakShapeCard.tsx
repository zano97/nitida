import { Card, CardHeader, CardTitle, CardContent, CardDescription } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import type { PeakShape } from "@/types/api";

/**
 * Compact card for picking the peak lineshape used by the fit.
 *
 * The same component is rendered on FitPage and MapPage — both pages read from
 * (and write to) the same `appStore.peakShape`, so changing it in one place
 * updates the other automatically.
 */
export function PeakShapeCard({
  value,
  onChange,
}: {
  value: PeakShape;
  onChange: (s: PeakShape) => void;
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Peak shape</CardTitle>
        <CardDescription>Lineshape used by both single-fit and map fit.</CardDescription>
      </CardHeader>
      <CardContent>
        <RadioGroup
          value={value}
          onValueChange={(v) => onChange(v as PeakShape)}
          className="space-y-2"
        >
          <ShapeOption
            id="ps-lor"
            value="lorentzian"
            current={value}
            label="Lorentzian"
            hint="Sharp natural-linewidth profile — standard for most Raman peaks."
          />
          <ShapeOption
            id="ps-gau"
            value="gaussian"
            current={value}
            label="Gaussian"
            hint="Faster drop in the wings — good for instrumentally broadened peaks."
          />
          <ShapeOption
            id="ps-voi"
            value="voigt"
            current={value}
            label={<>Pseudo-Voigt <span className="text-xs text-muted-foreground">(η·L + (1−η)·G)</span></>}
            hint="Mix of Lorentzian and Gaussian with a fitted mixing η ∈ [0,1]."
          />
        </RadioGroup>
      </CardContent>
    </Card>
  );
}

function ShapeOption({
  id,
  value,
  current,
  label,
  hint,
}: {
  id: string;
  value: PeakShape;
  current: PeakShape;
  label: React.ReactNode;
  hint: string;
}) {
  const selected = current === value;
  return (
    <label
      htmlFor={id}
      className={
        "flex cursor-pointer items-start gap-2 rounded-md border px-2.5 py-2 transition-colors " +
        (selected ? "border-primary bg-primary/5" : "border-input hover:bg-accent")
      }
    >
      <RadioGroupItem value={value} id={id} className="mt-0.5" />
      <div className="flex-1">
        <Label htmlFor={id} className="font-normal cursor-pointer">{label}</Label>
        <p className="mt-0.5 text-xs text-muted-foreground">{hint}</p>
      </div>
    </label>
  );
}
