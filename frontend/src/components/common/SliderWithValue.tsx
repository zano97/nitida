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
}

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
}: SliderWithValueProps) {
  const displayValue = precision !== undefined ? value.toFixed(precision) : String(value);
  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between">
        <Label className="text-sm">{label}</Label>
        <span className="text-sm tabular-nums text-muted-foreground">
          {displayValue}
          {suffix ? ` ${suffix}` : ""}
        </span>
      </div>
      <Slider
        value={[value]}
        min={min}
        max={max}
        step={step}
        onValueChange={(v) => onChange(v[0])}
      />
      {description && <p className="text-xs text-muted-foreground">{description}</p>}
    </div>
  );
}
