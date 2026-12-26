import { OptionalNumberInput } from "@/components/common/NumberInput";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { AUTOMATIC, isInvalid, type Outliers, type Range } from "@/components/map/ranges";

interface RangeFieldsProps {
  labels: [min: string, max: string];
  value: Range;
  /** The automatic ends, when they are known: shown in the empty fields. */
  auto?: [number, number] | null;
  /** Offered to be left out of the scale. */
  outliers?: Outliers | null;
  /** What an empty field means when there is no automatic value to show. */
  empty?: string;
  step?: number;
  onChange: (value: Range) => void;
}

/** The two ends of a scale. An empty one is automatic. */
export function RangeFields({
  labels, value, auto = null, outliers = null, empty = "Auto", step = 0.1, onChange,
}: RangeFieldsProps) {
  const invalid = isInvalid(value, auto);
  const automatic = value[0] === null && value[1] === null;
  const short = (x: number) => Number(x.toPrecision(5));
  const field = (end: 0 | 1) => (
    <div>
      <Label className="text-xs">{labels[end]}</Label>
      <OptionalNumberInput
        aria-label={labels[end]}
        aria-invalid={invalid}
        style={invalid ? { borderColor: "var(--viz-err)" } : undefined}
        value={value[end]}
        placeholder={auto ? `Auto: ${short(auto[end])}` : empty}
        step={step}
        onChange={(v) => onChange(end === 0 ? [v, value[1]] : [value[0], v])}
      />
    </div>
  );
  return (
    <div>
      <div className="grid grid-cols-2 gap-2">
        {field(0)}
        {field(1)}
      </div>
      {invalid && (
        <p role="alert" className="mt-1 text-xs" style={{ color: "var(--viz-err)" }}>
          {labels[0]} must be below {labels[1]}. Not applied.
        </p>
      )}
      {automatic ? outliers && (
        <Button size="xs" variant="outline" className="mt-2"
          title="Values more than 5 standard deviations from the median take up the scale of all the others"
          onClick={() => onChange([short(outliers.others[0]), short(outliers.others[1])])}>
          Leave out {outliers.count} {outliers.count === 1 ? "outlier" : "outliers"}
        </Button>
      ) : (
        <Button size="xs" variant="outline" className="mt-2" onClick={() => onChange(AUTOMATIC)}>Back to automatic</Button>
      )}
    </div>
  );
}
