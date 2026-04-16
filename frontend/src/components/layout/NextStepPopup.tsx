import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useLocation, useNavigate } from "react-router-dom";
import { ArrowRight, X, Crop, Activity, Grid3x3, SlidersHorizontal } from "lucide-react";
import { getDataInfo } from "@/api/data";

/**
 * Workflow step definition.
 *   completedWhen — returns true when this step is done (popup should appear)
 *   showOnPages   — only show the popup when the user is on one of these pages
 *                   (avoids nagging if they're already on the target page)
 *   targetPath    — where "Go →" navigates
 */
interface Step {
  label: string;
  description: string;
  icon: React.ElementType;
  completedWhen: (info: any) => boolean;
  showOnPages: string[];
  targetPath: string;
}

const STEPS: Step[] = [
  {
    label: "Background subtraction",
    description: "Subtract the baseline to isolate peak features.",
    icon: SlidersHorizontal,
    completedWhen: (i) => i?.loaded && !i?.background_subtracted,
    showOnPages: ["/"],
    targetPath: "/background",
  },
  {
    label: "Spectrum cropping",
    description: "Select the Raman-shift range to analyze.",
    icon: Crop,
    completedWhen: (i) => i?.background_subtracted && !i?.has_crop,
    showOnPages: ["/", "/background"],
    targetPath: "/crop",
  },
  {
    label: "Peak fitting",
    description: "Fit peaks on the reference spectrum.",
    icon: Activity,
    completedWhen: (i) => i?.has_crop && !i?.has_fit,
    showOnPages: ["/", "/background", "/crop"],
    targetPath: "/fit",
  },
  {
    label: "Map analysis",
    description: "Apply the fit to every spectrum in the map.",
    icon: Grid3x3,
    completedWhen: (i) => i?.has_fit && !i?.has_map_results,
    showOnPages: ["/", "/background", "/crop", "/fit"],
    targetPath: "/map",
  },
];

/**
 * Floating popup that suggests the next workflow step.
 * Styled like MapProgressWidget — compact, fixed, non-invasive.
 * Rendered globally in main.tsx so it persists across pages.
 */
export function NextStepPopup() {
  const { data: info } = useQuery({
    queryKey: ["data", "info"],
    queryFn: getDataInfo,
  });

  const location = useLocation();
  const navigate = useNavigate();

  // Find the first step whose "completed" predicate is true
  const activeStep = STEPS.find((s) => s.completedWhen(info));

  // Don't show if no data loaded or no active step
  const shouldShow =
    activeStep &&
    info?.loaded &&
    activeStep.showOnPages.includes(location.pathname);

  // Allow user to dismiss the popup for the current step
  const [dismissed, setDismissed] = useState<string | null>(null);
  useEffect(() => {
    // Reset dismissal when the active step changes
    setDismissed(null);
  }, [activeStep?.label]);

  if (!shouldShow || dismissed === activeStep?.label) return null;

  const Icon = activeStep.icon;

  return (
    <div
      className="z-50 flex items-center gap-3 rounded-xl bg-card border border-border shadow-lg pl-4 pr-2 py-3 animate-slide-in max-w-xs"
      style={{ position: "fixed", top: 72, right: 24 }}
    >
      {/* Icon */}
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
        <Icon className="h-4.5 w-4.5" />
      </div>

      {/* Text */}
      <div className="flex-1 min-w-0">
        <p className="text-xs font-semibold text-muted-foreground leading-none">
          Next step
        </p>
        <p className="text-sm font-semibold leading-tight mt-0.5 truncate">
          {activeStep.label}
        </p>
        <p className="text-[11px] text-muted-foreground leading-snug mt-0.5">
          {activeStep.description}
        </p>
      </div>

      {/* Actions */}
      <div className="flex flex-col gap-1 shrink-0">
        <button
          onClick={() => navigate(activeStep.targetPath)}
          className="flex items-center gap-1 rounded-md bg-primary px-2.5 py-1 text-xs font-medium text-primary-foreground hover:bg-primary/90 transition-colors"
        >
          Go <ArrowRight className="h-3 w-3" />
        </button>
        <button
          onClick={() => setDismissed(activeStep.label)}
          className="flex items-center justify-center rounded-md px-2.5 py-1 text-xs text-muted-foreground hover:bg-muted transition-colors"
        >
          <X className="h-3 w-3" />
        </button>
      </div>
    </div>
  );
}
