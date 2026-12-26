import { Checkbox } from "@/components/ui/checkbox";
import { useAppStore } from "@/store/appStore";

/** One choice for all the figures of the map: it is about the data, not about a drawing. */
export function HideNoise() {
  const checked = useAppStore((s) => s.hideNoise);
  const setHideNoise = useAppStore((s) => s.setHideNoise);
  return (
    <label className="flex cursor-pointer items-start gap-2 text-sm"
      title="Where the whole band is less than 5 times above the noise, the position and the width found are those of the noise">
      <Checkbox className="mt-0.5" checked={checked} onCheckedChange={(v) => setHideNoise(v === true)} />
      Hide the pixels where the peak is not above the noise
    </label>
  );
}
