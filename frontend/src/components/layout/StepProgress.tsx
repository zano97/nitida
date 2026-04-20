import { useQuery } from "@tanstack/react-query";
import { useNavigate, useLocation } from "react-router-dom";
import { getDataInfo } from "@/api/data";
import { cn } from "@/lib/utils";

type Step = { idx: string; label: string; to: string; key: "data" | "background" | "crop" | "fit" | "map" | null };

const STEPS: Step[] = [
  { idx: "01", label: "Data",         to: "/",             key: "data" },
  { idx: "02", label: "Background",   to: "/background",   key: "background" },
  { idx: "03", label: "Crop",         to: "/crop",         key: "crop" },
  { idx: "04", label: "Peak Fit",     to: "/fit",          key: "fit" },
  { idx: "05", label: "Map",          to: "/map",          key: "map" },
  { idx: "06", label: "Multivariate", to: "/multivariate", key: null },
];

export function StepProgress() {
  const nav = useNavigate();
  const loc = useLocation();
  const { data: info } = useQuery({
    queryKey: ["data", "info"],
    queryFn: getDataInfo,
    staleTime: 5_000,
  });

  const completed: Record<string, boolean> = {
    data: !!info?.loaded,
    background: !!info?.background_subtracted,
    crop: !!info?.has_crop,
    fit: !!info?.has_fit,
    map: !!info?.has_map_results,
  };

  const activePath = loc.pathname;

  return (
    <div className="step-rail">
      {STEPS.map((s) => {
        const done = s.key ? completed[s.key] : false;
        const active = s.to === "/" ? activePath === "/" : activePath.startsWith(s.to);
        return (
          <button
            key={s.idx}
            className={cn("step", done && "done", active && "active")}
            onClick={() => nav(s.to)}
            type="button"
          >
            <span className="dot" />
            <span>
              {s.idx} · {s.label}
            </span>
          </button>
        );
      })}
    </div>
  );
}
