import { Check } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { getDataInfo } from "@/api/data";
import { cn } from "@/lib/utils";

const STEPS = ["Data", "Background", "Fit", "Map"] as const;

export function StepProgress() {
  const { data: info } = useQuery({
    queryKey: ["data", "info"],
    queryFn: getDataInfo,
    staleTime: 5_000, // 5 seconds — keeps stepper responsive
  });

  const completed = {
    Data: !!info?.loaded,
    Background: !!info?.background_subtracted,
    Fit: !!info?.has_fit,
    Map: !!info?.has_map_results,
  };

  return (
    <div className="hidden items-center gap-3 rounded-lg bg-muted/30 px-4 py-2 md:flex">
      {STEPS.map((step, i) => {
        const done = completed[step];
        return (
          <div key={step} className="flex items-center gap-2">
            <div
              className={cn(
                "flex h-6 w-6 items-center justify-center rounded-full border-2 text-xs font-semibold transition-all duration-300",
                done
                  ? "border-primary bg-primary text-primary-foreground"
                  : "border-muted-foreground/30 text-muted-foreground",
              )}
            >
              {done ? <Check className="h-3 w-3 animate-fade-in" /> : i + 1}
            </div>
            <span
              className={cn(
                "text-xs font-medium",
                done ? "text-foreground" : "text-muted-foreground",
              )}
            >
              {step}
            </span>
            {i < STEPS.length - 1 && <div className="h-px w-6 bg-border" />}
          </div>
        );
      })}
    </div>
  );
}
