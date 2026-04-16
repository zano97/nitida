import { useState } from "react";
import { Map, Check, BarChart3 } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter,
} from "@/components/ui/dialog";

export interface HeatmapParameter {
  name: string;
  label: string;
  description?: string;
}

interface ParameterSelectorDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  parameters: HeatmapParameter[];
  onConfirm: (selected: string[]) => void;
}

export function ParameterSelectorDialog({
  open,
  onOpenChange,
  parameters,
  onConfirm,
}: ParameterSelectorDialogProps) {
  const [selected, setSelected] = useState<Set<string>>(new Set());

  const toggle = (name: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  };

  const selectAll = () => setSelected(new Set(parameters.map((p) => p.name)));
  const clearAll = () => setSelected(new Set());

  const handleConfirm = () => {
    onConfirm(Array.from(selected));
    onOpenChange(false);
    setSelected(new Set());
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-base">
            <Map className="h-4 w-4" />
            Select Heatmap Parameters
          </DialogTitle>
          <DialogDescription>
            Choose which parameters to visualise as spatial heatmaps. The AI will generate a map for each selected parameter.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-3 py-2">
          <div className="flex items-center justify-between">
            <span className="text-xs text-muted-foreground">
              {selected.size} of {parameters.length} selected
            </span>
            <div className="flex gap-2">
              <button onClick={selectAll} className="text-xs text-primary hover:underline">
                Select all
              </button>
              <button onClick={clearAll} className="text-xs text-muted-foreground hover:underline">
                Clear
              </button>
            </div>
          </div>

          <div className="grid gap-1.5 max-h-[50vh] overflow-y-auto pr-1">
            {parameters.map((p) => {
              const isSelected = selected.has(p.name);
              return (
                <button
                  key={p.name}
                  onClick={() => toggle(p.name)}
                  className={`flex items-center gap-3 rounded-lg border px-3 py-2.5 text-left transition-all ${
                    isSelected
                      ? "border-primary bg-primary/5"
                      : "border-border hover:bg-muted/50"
                  }`}
                >
                  <div
                    className={`flex h-5 w-5 shrink-0 items-center justify-center rounded border transition-colors ${
                      isSelected
                        ? "border-primary bg-primary text-primary-foreground"
                        : "border-muted-foreground/30"
                    }`}
                  >
                    {isSelected && <Check className="h-3 w-3" />}
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="text-sm font-medium">{p.label}</p>
                    {p.description && (
                      <p className="text-[11px] text-muted-foreground mt-0.5 font-mono">
                        {p.description}
                      </p>
                    )}
                  </div>
                  <BarChart3 className="h-3.5 w-3.5 shrink-0 text-muted-foreground/40" />
                </button>
              );
            })}
          </div>
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button onClick={handleConfirm} disabled={selected.size === 0}>
            <Map className="mr-1.5 h-3.5 w-3.5" />
            Generate {selected.size || ""} heatmap{selected.size !== 1 ? "s" : ""}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
