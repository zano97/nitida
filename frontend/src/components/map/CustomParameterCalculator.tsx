import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Calculator, Sparkles } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Button } from "@/components/ui/button";
import { calculateCustomParameter } from "@/api/map";
import { toast } from "sonner";

const QUICK_TEMPLATES: Array<[string, (params: string[]) => string]> = [
  ["I_D / I_G", (p) => `${p.find((x) => /peak1_amp|amp/i.test(x)) ?? "peak1_amp"} / ${p.find((x) => /peak2_amp/i.test(x)) ?? "peak2_amp"}`],
  ["Sum of all amplitudes", (p) => p.filter((x) => x.includes("_amp")).join(" + ") || "peak1_amp"],
  ["Position difference p1-p2", (p) => {
    const p1 = p.find((x) => /peak1_pos/i.test(x)) ?? "peak1_pos";
    const p2 = p.find((x) => /peak2_pos/i.test(x)) ?? "peak2_pos";
    return `${p1} - ${p2}`;
  }],
];

export function CustomParameterCalculator({ parameters }: { parameters: string[] }) {
  const [name, setName] = useState("");
  const [expression, setExpression] = useState("");
  const qc = useQueryClient();

  const calcMut = useMutation({
    mutationFn: () => calculateCustomParameter({ expression, name: name || undefined }),
    onSuccess: (r) => {
      setName("");
      setExpression("");
      qc.invalidateQueries({ queryKey: ["map"] });
    },
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-base">
          <Calculator className="h-4 w-4" /> Custom parameter calculator
        </CardTitle>
        <CardDescription>
          Write arithmetic expressions using available parameters and numpy functions:
          <code className="mx-1 rounded bg-muted px-1 text-xs">sqrt, log, log10, exp, abs, maximum, minimum, nanmean, where</code>.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div>
          <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            Available parameters
          </p>
          <div className="flex flex-wrap gap-1.5">
            {parameters.map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => setExpression((e) => (e ? `${e} ${p}` : p))}
                className="rounded bg-muted px-2 py-0.5 font-mono text-xs hover:bg-accent"
              >
                {p}
              </button>
            ))}
          </div>
        </div>

        <div>
          <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            Quick templates
          </p>
          <div className="flex flex-wrap gap-2">
            {QUICK_TEMPLATES.map(([label, build]) => (
              <Button
                key={label}
                variant="outline"
                size="sm"
                onClick={() => setExpression(build(parameters))}
              >
                <Sparkles className="mr-1 h-3 w-3" />
                {label}
              </Button>
            ))}
          </div>
        </div>

        <div>
          <Label className="text-xs">Result name (optional)</Label>
          <Input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. I_D_over_I_G" />
        </div>

        <div>
          <Label className="text-xs">Expression</Label>
          <Textarea
            value={expression}
            onChange={(e) => setExpression(e.target.value)}
            rows={3}
            placeholder="peak1_amp / peak2_amp"
            className="font-mono"
          />
        </div>

        <Button
          onClick={() => calcMut.mutate()}
          disabled={!expression || calcMut.isPending}
        >
          Calculate
        </Button>
      </CardContent>
    </Card>
  );
}
