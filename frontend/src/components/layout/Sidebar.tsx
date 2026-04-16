import { NavLink } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Upload,
  SlidersHorizontal,
  Crop,
  Activity,
  Grid3x3,
  Sigma,
  Sparkles,
  Settings,
  Check,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { useUiStore } from "@/store/uiStore";
import { getDataInfo } from "@/api/data";
import { QuickSpectrumViewer } from "./QuickSpectrumViewer";

const NAV_ITEMS = [
  { to: "/", label: "Data", icon: Upload, exact: true, step: "data" },
  { to: "/background", label: "Background", icon: SlidersHorizontal, step: "background" },
  { to: "/crop", label: "Crop", icon: Crop, step: "crop" },
  { to: "/fit", label: "Peak Fit", icon: Activity, step: "fit" },
  { to: "/map", label: "Map Analysis", icon: Grid3x3, step: "map" },
  { to: "/multivariate", label: "Multivariate", icon: Sigma, step: null },
  { to: "/ai", label: "AI Assistant", icon: Sparkles, step: null },
  { to: "/settings", label: "Settings", icon: Settings, step: null },
] as const;

export function Sidebar() {
  const collapsed = useUiStore((s) => s.sidebarCollapsed);
  const { data: info } = useQuery({
    queryKey: ["data", "info"],
    queryFn: getDataInfo,
    staleTime: 10_000,
  });

  const completed: Record<string, boolean> = {
    data: !!info?.loaded,
    background: !!info?.background_subtracted,
    crop: !!info?.has_crop,
    fit: !!info?.has_fit,
    map: !!info?.has_map_results,
  };

  return (
    <aside
      className={cn(
        "sticky top-16 hidden h-[calc(100vh-4rem)] flex-col border-r border-border bg-card/40 backdrop-blur-sm transition-all duration-300 lg:flex",
        collapsed ? "w-16" : "w-64",
      )}
    >
      <nav className="flex-1 space-y-1 px-3 py-4 overflow-y-auto">
        {NAV_ITEMS.map(({ to, label, icon: Icon, step, ...rest }) => {
          const exact = "exact" in rest ? rest.exact : false;
          const done = step ? completed[step] : false;
          const isMapDisabled = step === "map" && info?.loaded && info.data_mode !== "map";
          return (
            <NavLink
              key={to}
              to={to}
              end={exact}
              className={({ isActive }) =>
                cn(
                  "group flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-all duration-150 relative",
                  "hover:bg-primary/8 hover:text-foreground hover:shadow-sm hover:translate-x-0.5",
                  isActive && "bg-primary/10 text-primary shadow-sm border-l-2 border-primary",
                  isMapDisabled && "opacity-40",
                )
              }
              title={isMapDisabled ? "Requires 2D map data" : undefined}
            >
              <div className="relative flex-shrink-0">
                <Icon className="h-4 w-4" />
                {done && (
                  <div className="absolute -top-1 -right-1 flex h-3 w-3 items-center justify-center rounded-full bg-green-500">
                    <Check className="h-2 w-2 text-white" />
                  </div>
                )}
              </div>
              {!collapsed && (
                <>
                  <span className="flex-1">{label}</span>
                  {done && (
                    <span className="flex h-5 items-center rounded-full bg-green-100 dark:bg-green-900/30 px-1.5 text-[10px] font-semibold text-green-700 dark:text-green-300">
                      Done
                    </span>
                  )}
                </>
              )}
            </NavLink>
          );
        })}
      </nav>

      {!collapsed && (
        <div className="border-t border-border p-3">
          <QuickSpectrumViewer />
        </div>
      )}
    </aside>
  );
}
