import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { SliderWithValue } from "@/components/common/SliderWithValue";
import { PeakColorPicker } from "@/components/fit/PeakColorPicker";
import { useAppStore } from "@/store/appStore";

const FONTS = [
  { key: "title", label: "Title font", min: 8, max: 48 },
  { key: "axes", label: "Axes font", min: 8, max: 32 },
  { key: "ticks", label: "Ticks font", min: 6, max: 24 },
  { key: "legend", label: "Legend font", min: 8, max: 24 },
] as const;

/** Labels, fonts and colours of the figure to save. The chart shows it while this is open. */
export function FigureStyle({ peakNames, backgroundName, onOpenChange }: {
  peakNames: string[];
  /** What the background is called when the user gives it no name. */
  backgroundName?: string;
  onOpenChange: (open: boolean) => void;
}) {
  const labels = useAppStore((s) => s.publicationLabels);
  const fonts = useAppStore((s) => s.publicationFonts);
  const colors = useAppStore((s) => s.publicationColors);
  const legends = useAppStore((s) => s.publicationLegends);
  const {
    setPublicationLabels, setPublicationFonts, setPublicationColors, setPublicationLegends,
  } = useAppStore.getState();

  const text = (id: string, label: string, value: string, onChange: (v: string) => void, placeholder?: string) => (
    <div key={id}>
      <Label htmlFor={id} className="text-xs">{label}</Label>
      <Input id={id} value={value} placeholder={placeholder} onChange={(e) => onChange(e.target.value)} />
    </div>
  );
  const color = (id: string, label: string, value: string, onChange: (v: string) => void) => (
    <div className="flex items-center gap-2">
      <Label htmlFor={id} className="text-xs">{label}</Label>
      <input id={id} type="color" value={value} onChange={(e) => onChange(e.target.value)}
        className="h-7 w-10 cursor-pointer rounded border" />
    </div>
  );

  return (
    <details className="rounded-md border bg-muted/10 p-3" onToggle={(e) => onOpenChange(e.currentTarget.open)}>
      <summary className="cursor-pointer text-sm font-medium">Figure to save: labels, fonts and colours</summary>
      <div className="mt-3 space-y-4">
        <div className="grid grid-cols-3 gap-3">
          {text("figure-title", "Title", labels.title, (title) => setPublicationLabels({ title }), "Raman Spectrum Deconvolution")}
          {text("figure-x", "X label", labels.xLabel, (xLabel) => setPublicationLabels({ xLabel }))}
          {text("figure-y", "Y label", labels.yLabel, (yLabel) => setPublicationLabels({ yLabel }))}
          {text("legend-data", "Name of the data", legends.data, (data) => setPublicationLegends({ data }))}
          {text("legend-fit", "Name of the fit", legends.fit, (fit) => setPublicationLegends({ fit }))}
          {text("legend-background", "Name of the background", legends.background,
            (background) => setPublicationLegends({ background }), backgroundName ?? "Background")}
        </div>
        <div className="grid grid-cols-2 gap-4">
          {FONTS.map(({ key, label, min, max }) => (
            <SliderWithValue key={key} label={label} value={fonts[key]} min={min} max={max}
              onChange={(size) => setPublicationFonts({ [key]: size })} />
          ))}
        </div>
        <div className="flex items-center gap-6">
          {color("color-data", "Data", colors.data, (data) => setPublicationColors({ data }))}
          {color("color-fit", "Fit", colors.fit, (fit) => setPublicationColors({ fit }))}
          <span className="text-xs text-muted-foreground">
            Peaks are named in the peak table. For a figure without a title, type a space in its field.
          </span>
        </div>
        <PeakColorPicker names={peakNames} />
      </div>
    </details>
  );
}
