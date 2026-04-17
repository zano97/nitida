import { useMemo, useState } from "react";
import { Layers, Check } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter,
} from "@/components/ui/dialog";

export interface MvaFigureOption {
  /** Composite identifier "model_id::view" used to identify the selection. */
  name: string;
  model_id: string;
  method: string;
  view: string;
  label: string;
}

interface MvaFigureSelectorDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  figures: MvaFigureOption[];
  onConfirm: (selected: MvaFigureOption[]) => void;
}

function prettyMethod(method: string): string {
  const labels: Record<string, string> = {
    pca: "PCA",
    nmf: "NMF",
    vca: "VCA",
    mcr: "MCR-ALS",
    mcr_als: "MCR-ALS",
    umap: "UMAP",
    tsne: "t-SNE",
    plsda: "PLS-DA",
    cluster_kmeans: "K-Means",
    cluster_gmm: "GMM",
    cluster_agglomerative: "Agglomerative",
    cluster_hdbscan: "HDBSCAN",
    cluster_spectral: "Spectral Clustering",
  };
  return labels[method] || method;
}

export function MvaFigureSelectorDialog({
  open,
  onOpenChange,
  figures,
  onConfirm,
}: MvaFigureSelectorDialogProps) {
  const [selected, setSelected] = useState<Set<string>>(new Set());

  // Group figures by model so the user sees them organized
  const grouped = useMemo(() => {
    const map = new Map<string, { method: string; model_id: string; views: MvaFigureOption[] }>();
    for (const f of figures) {
      const key = `${f.model_id}`;
      if (!map.has(key)) {
        map.set(key, { method: f.method, model_id: f.model_id, views: [] });
      }
      map.get(key)!.views.push(f);
    }
    return Array.from(map.values());
  }, [figures]);

  const toggle = (name: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  };

  const selectAll = () => setSelected(new Set(figures.map((f) => f.name)));
  const clearAll = () => setSelected(new Set());

  const handleConfirm = () => {
    const chosen = figures.filter((f) => selected.has(f.name));
    onConfirm(chosen);
    onOpenChange(false);
    setSelected(new Set());
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-base">
            <Layers className="h-4 w-4" />
            Select Multivariate Figures
          </DialogTitle>
          <DialogDescription>
            Choose which multivariate visualizations the assistant should render and interpret.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-3 py-2">
          <div className="flex items-center justify-between">
            <span className="text-xs text-muted-foreground">
              {selected.size} of {figures.length} selected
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

          <div className="space-y-3 max-h-[55vh] overflow-y-auto pr-1">
            {grouped.map((group) => (
              <div key={group.model_id} className="space-y-1">
                <div className="text-xs font-medium text-muted-foreground">
                  {prettyMethod(group.method)}
                  <span className="ml-2 text-muted-foreground/50 font-mono text-[10px]">
                    {group.model_id.slice(0, 8)}
                  </span>
                </div>
                <div className="grid gap-1.5">
                  {group.views.map((f) => {
                    const isSelected = selected.has(f.name);
                    return (
                      <button
                        key={f.name}
                        onClick={() => toggle(f.name)}
                        className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-left text-xs transition-colors ${
                          isSelected
                            ? "border-primary bg-primary/5"
                            : "hover:bg-muted/40"
                        }`}
                      >
                        <span
                          className={`flex h-4 w-4 shrink-0 items-center justify-center rounded border ${
                            isSelected
                              ? "border-primary bg-primary text-primary-foreground"
                              : "border-muted-foreground/40"
                          }`}
                        >
                          {isSelected && <Check className="h-3 w-3" />}
                        </span>
                        <span className="flex-1 capitalize">
                          {f.view.replace(/_/g, " ")}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button onClick={handleConfirm} disabled={selected.size === 0}>
            Render {selected.size} figure{selected.size === 1 ? "" : "s"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
