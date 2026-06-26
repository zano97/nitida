import { useNavigate, useLocation } from "react-router-dom";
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
  type LucideIcon,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { getDataInfo } from "@/api/data";
import { useUiStore } from "@/store/uiStore";
import { QuickSpectrumViewer } from "./QuickSpectrumViewer";
import { UpdateBanner } from "./UpdateBanner";

type NavStep = {
  to: string;
  label: string;
  icon: LucideIcon;
  exact?: boolean;
  step?: "data" | "background" | "crop" | "fit" | "map";
  idx?: string;
};

const PIPELINE: NavStep[] = [
  { to: "/",             label: "Data",         icon: Upload,            exact: true, step: "data",       idx: "01" },
  { to: "/background",   label: "Background",   icon: SlidersHorizontal,              step: "background", idx: "02" },
  { to: "/crop",         label: "Crop",         icon: Crop,                            step: "crop",       idx: "03" },
  { to: "/fit",          label: "Peak Fit",     icon: Activity,                        step: "fit",        idx: "04" },
  { to: "/map",          label: "Map Analysis", icon: Grid3x3,                         step: "map",        idx: "05" },
  { to: "/multivariate", label: "Multivariate", icon: Sigma,                                               idx: "06" },
];

const TOOLS: NavStep[] = [
  { to: "/ai",       label: "AI Assistant", icon: Sparkles },
  { to: "/settings", label: "Settings",     icon: Settings },
];

export function Sidebar() {
  const nav = useNavigate();
  const loc = useLocation();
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

  const isActive = (item: NavStep) =>
    item.exact ? loc.pathname === item.to : loc.pathname.startsWith(item.to);

  const renderItem = (item: NavStep, tool = false) => {
    const Icon = item.icon;
    const active = isActive(item);
    const done = item.step ? completed[item.step] : false;
    const disabled = item.step === "map" && info?.loaded && info.data_mode !== "map";
    return (
      <button
        key={item.to}
        className={cn("nav-item", active && "active", disabled && "disabled")}
        onClick={() => !disabled && nav(item.to)}
        title={disabled ? "Requires 2D map data" : item.label}
        type="button"
      >
        <span className="nav-index">{tool ? "·" : (item.idx ?? "")}</span>
        <Icon className="nav-ic" />
        <span className="nav-label">{item.label}</span>
        {item.step && <span className={cn("nav-check", done && "done")} />}
      </button>
    );
  };

  return (
    <aside className="app-sidebar">
      <div className="side-aurora" aria-hidden />
      <div className="side-scroll">
        <div className="nav-section-label">Pipeline</div>
        {PIPELINE.map((x) => renderItem(x))}
        <div className="nav-section-label">Tools</div>
        {TOOLS.map((x) => renderItem(x, true))}
      </div>
      {!collapsed && (
        <div style={{ padding: "10px 14px", borderTop: "1px solid var(--line)", minWidth: 0, position: "relative" }}>
          <QuickSpectrumViewer />
        </div>
      )}
      {!collapsed && <UpdateBanner />}
    </aside>
  );
}
