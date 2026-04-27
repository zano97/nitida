import { useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Calculator, Sparkles, Loader2 } from "lucide-react";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Button } from "@/components/ui/button";
import { calculateCustomParameter } from "@/api/map";

const QUICK_TEMPLATES: Array<[string, (p: string[]) => string]> = [
  ["I_D / I_G", (p) =>
    `${p.find((x) => /peak1_amp/i.test(x)) ?? "peak1_amp"} / ${p.find((x) => /peak2_amp/i.test(x)) ?? "peak2_amp"}`],
  ["Lorentzian area (p1)", (p) =>
    `(pi / 2) * ${p.find((x) => /peak1_amp/.test(x)) ?? "peak1_amp"} * ${p.find((x) => /peak1_fwhm/.test(x)) ?? "peak1_fwhm"}`],
  ["Lorentzian area (p2)", (p) =>
    `(pi / 2) * ${p.find((x) => /peak2_amp/.test(x)) ?? "peak2_amp"} * ${p.find((x) => /peak2_fwhm/.test(x)) ?? "peak2_fwhm"}`],
  ["Gaussian area (p1)", (p) =>
    `sqrt(pi / log(2)) / 2 * ${p.find((x) => /peak1_amp/.test(x)) ?? "peak1_amp"} * ${p.find((x) => /peak1_fwhm/.test(x)) ?? "peak1_fwhm"}`],
  ["Gaussian area (p2)", (p) =>
    `sqrt(pi / log(2)) / 2 * ${p.find((x) => /peak2_amp/.test(x)) ?? "peak2_amp"} * ${p.find((x) => /peak2_fwhm/.test(x)) ?? "peak2_fwhm"}`],
  // Universal Voigt-area formula that collapses to the Lorentzian / Gaussian
  // area when η = 1 / η = 0. Works for any peak shape because the map always
  // emits peak{i}_eta (= 1 for Lorentzian, 0 for Gaussian, fitted η for Voigt).
  ["Voigt area (p1)", (p) => {
    const amp = p.find((x) => /peak1_amp/.test(x)) ?? "peak1_amp";
    const fwhm = p.find((x) => /peak1_fwhm/.test(x)) ?? "peak1_fwhm";
    const eta = p.find((x) => /peak1_eta/.test(x)) ?? "peak1_eta";
    return `${amp} * ${fwhm} * (${eta} * pi / 2 + (1 - ${eta}) * sqrt(pi / log(2)) / 2)`;
  }],
  ["Voigt area (p2)", (p) => {
    const amp = p.find((x) => /peak2_amp/.test(x)) ?? "peak2_amp";
    const fwhm = p.find((x) => /peak2_fwhm/.test(x)) ?? "peak2_fwhm";
    const eta = p.find((x) => /peak2_eta/.test(x)) ?? "peak2_eta";
    return `${amp} * ${fwhm} * (${eta} * pi / 2 + (1 - ${eta}) * sqrt(pi / log(2)) / 2)`;
  }],
  ["Sum of amplitudes", (p) =>
    p.filter((x) => x.includes("_amp")).join(" + ") || "peak1_amp"],
  ["Position difference", (p) => {
    const p1 = p.find((x) => /peak1_pos/i.test(x)) ?? "peak1_pos";
    const p2 = p.find((x) => /peak2_pos/i.test(x)) ?? "peak2_pos";
    return `${p1} - ${p2}`;
  }],
];

/**
 * Inline expanding calculator — renders as a button that expands into a panel
 * (liquid-glass style, same pattern as QuickSpectrumViewer).
 */
export function CustomParameterCalculator({ parameters }: { parameters: string[] }) {
  const [expanded, setExpanded] = useState(false);
  const [name, setName] = useState("");
  const [expression, setExpression] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const qc = useQueryClient();

  const calcMut = useMutation({
    mutationFn: () => calculateCustomParameter({ expression, name: name || undefined }),
    onSuccess: (r) => {
      setName("");
      setExpression("");
      setExpanded(false);
      // Atomic update via the version echoed by the backend.
      if (typeof r.map_results_version === "number") {
        qc.setQueryData(["map", "results"], (prev: any) =>
          prev ? { ...prev, map_results_version: r.map_results_version } : prev,
        );
      }
      qc.removeQueries({ queryKey: ["viz", "heatmap-plot"] });
      qc.removeQueries({ queryKey: ["viz", "surface-plot"] });
      qc.refetchQueries({ queryKey: ["map", "results"] });
      qc.invalidateQueries({ queryKey: ["map"] });
    },
  });

  /**
   * Insert `snippet` at the current cursor position of the textarea, or append
   * to the end if the textarea isn't focused. Adds single-space padding so
   * snippets compose naturally without sticking to neighbours.
   */
  const insertAtCursor = (snippet: string) => {
    const ta = textareaRef.current;
    setExpression((prev) => {
      // Default to append at the end.
      let start = prev.length;
      let end = prev.length;
      if (ta && document.activeElement === ta) {
        start = ta.selectionStart ?? prev.length;
        end = ta.selectionEnd ?? prev.length;
      }
      const before = prev.slice(0, start);
      const after = prev.slice(end);
      const needsLeadingSpace = before.length > 0 && !/\s$/.test(before);
      const needsTrailingSpace = after.length > 0 && !/^\s/.test(after);
      const padded =
        (needsLeadingSpace ? " " : "") + snippet + (needsTrailingSpace ? " " : "");
      const next = before + padded + after;
      // After React re-renders, put the caret right after the inserted snippet
      // (including the trailing space if any) and refocus the textarea.
      const caretAt = before.length + padded.length;
      requestAnimationFrame(() => {
        const el = textareaRef.current;
        if (!el) return;
        el.focus();
        try {
          el.setSelectionRange(caretAt, caretAt);
        } catch {
          /* some browsers throw for disabled textareas — ignore */
        }
      });
      return next;
    });
  };

  return (
    <div
      className={
        "rounded-lg border transition-all duration-300 ease-out overflow-hidden " +
        (expanded
          ? "bg-background shadow-lg border-primary/30"
          : "bg-transparent border-transparent")
      }
    >
      {/* Trigger button — becomes header when expanded */}
      <div className={expanded ? "p-2 border-b" : ""}>
        <Button
          size="sm"
          variant={expanded ? "ghost" : "outline"}
          className={"w-full text-xs " + (expanded ? "justify-start" : "")}
          onClick={() => setExpanded(!expanded)}
        >
          <Calculator className="h-3.5 w-3.5 mr-1.5" />
          {expanded ? "Custom parameter calculator" : "Add custom parameter"}
        </Button>
      </div>

      {/* Expanding body */}
      <div
        className="transition-all duration-300 ease-out"
        style={{
          maxHeight: expanded ? 720 : 0,
          opacity: expanded ? 1 : 0,
        }}
      >
        {expanded && (
          <div className="p-3 space-y-3">
            {/* Quick templates */}
            <div>
              <p className="mb-1.5 text-[10px] font-semibold uppercase tracking-wide text-muted-foreground">
                Quick formulas
                <span className="ml-1 font-normal normal-case tracking-normal text-muted-foreground/80">
                  (click to insert at cursor)
                </span>
              </p>
              <div className="flex flex-wrap gap-1">
                {QUICK_TEMPLATES.map(([label, build]) => (
                  <button
                    key={label}
                    type="button"
                    onClick={() => insertAtCursor(build(parameters))}
                    className="rounded border bg-muted/50 px-2 py-0.5 text-[11px] font-medium hover:bg-primary/10 hover:border-primary/30 transition-colors"
                    title="Insert at cursor position"
                  >
                    <Sparkles className="inline h-2.5 w-2.5 mr-0.5 text-primary/60" />
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* Available parameters */}
            <div>
              <p className="mb-1.5 text-[10px] font-semibold uppercase tracking-wide text-muted-foreground">
                Parameters <span className="font-normal">(click to insert)</span>
              </p>
              <div className="flex flex-wrap gap-1">
                {parameters.map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => insertAtCursor(p)}
                    className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] hover:bg-accent transition-colors"
                    title="Insert at cursor position"
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>

            {/* Expression */}
            <div>
              <Label className="text-[11px]">Expression</Label>
              <Textarea
                ref={textareaRef}
                value={expression}
                onChange={(e) => setExpression(e.target.value)}
                rows={2}
                placeholder="peak1_amp / peak2_amp"
                className="font-mono text-xs mt-0.5"
              />
              <p className="mt-1 text-[10px] text-muted-foreground leading-snug">
                Use parameter names directly. Math:{" "}
                <code className="font-mono">+ - * / ^</code> and{" "}
                <code className="font-mono">sqrt</code>,{" "}
                <code className="font-mono">log</code>,{" "}
                <code className="font-mono">log10</code>,{" "}
                <code className="font-mono">exp</code>,{" "}
                <code className="font-mono">sin</code>,{" "}
                <code className="font-mono">cos</code>, …{" "}
                Constants: <code className="font-mono">pi</code>,{" "}
                <code className="font-mono">e</code>.
              </p>
            </div>

            {/* Name + Calculate */}
            <div className="flex gap-2 items-end">
              <div className="flex-1">
                <Label className="text-[11px]">Name (optional)</Label>
                <Input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="e.g. area_ratio"
                  className="h-8 text-xs mt-0.5"
                />
              </div>
              <Button
                size="sm"
                onClick={() => calcMut.mutate()}
                disabled={!expression || calcMut.isPending}
                className="h-8 shrink-0"
              >
                {calcMut.isPending ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Calculator className="h-3 w-3" />
                )}
                <span className="ml-1">Calculate</span>
              </Button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
