import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { parameterLabel } from "@/components/map/parameterNames";
import { useMapResults } from "@/components/map/useMapResults";

/** The results of the map on screen, by the names of their peaks. */
export function ParameterSelect({ value, onChange }: {
  value: string | null;
  onChange: (parameter: string) => void;
}) {
  const { parameters, peakNames } = useMapResults();
  return (
    <Select value={value ?? ""} onValueChange={onChange}>
      {/* The quantity stands at the end, behind a name that may be long. */}
      <SelectTrigger aria-label="Parameter" className="h-auto min-h-9 text-left [&>span]:line-clamp-3 [&>span]:whitespace-normal">
        <SelectValue placeholder="Select…" />
      </SelectTrigger>
      <SelectContent>
        {parameters.map((p) => (
          <SelectItem key={p} value={p} title={`${p} in the exported tables`}>
            {parameterLabel(p, peakNames)}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
