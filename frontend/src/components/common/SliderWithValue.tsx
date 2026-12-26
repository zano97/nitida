import { Slider } from "@/components/ui/slider";
import { Label } from "@/components/ui/label";

interface SliderWithValueProps {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step?: number;
  precision?: number;
  suffix?: string;
  description?: string;
  /** For a value that spans many powers of ten: ten stops for each of them, shown as 1.3e5.
   *  min and max must be powers of ten; step and precision do not apply. */
  log?: boolean;
}

// Rounded to two digits, so that the value on screen is exactly the one that is used.
const fromExponent = (exponent: number) => Number((10 ** exponent).toPrecision(2));

export function SliderWithValue({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  precision,
  suffix,
  description,
  log = false,
}: SliderWithValueProps) {
  const displayValue = log
    ? value.toExponential().replace("e+", "e")
    : precision !== undefined
      ? value.toFixed(precision)
      : String(value);
  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between">
        <Label className="text-sm">{label}</Label>
        <span className="text-sm tabular-nums text-muted-foreground">
          {displayValue}
          {suffix ? ` ${suffix}` : ""}
        </span>
      </div>
      {log ? (
        <Slider
          aria-label={label}
          value={[Math.log10(value)]}
          min={Math.log10(min)}
          max={Math.log10(max)}
          step={0.1}
          onValueChange={(v) => onChange(fromExponent(v[0]))}
        />
      ) : (
        <Slider
          aria-label={label}
          value={[value]}
          min={min}
          max={max}
          step={step}
          onValueChange={(v) => onChange(v[0])}
        />
      )}
      {description && <p className="text-xs text-muted-foreground">{description}</p>}
    </div>
  );
}
