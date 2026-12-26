import { useLocation, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Settings, Sparkles, type LucideIcon } from "lucide-react";

import { getDataInfo } from "@/api/data";
import { cn } from "@/lib/utils";
import { useUiStore } from "@/store/uiStore";
import { QuickSpectrumViewer } from "./QuickSpectrumViewer";
import { isOnPage, nextStep, STEPS, whyNot } from "./steps";
import { UpdateBanner } from "./UpdateBanner";

const TOOLS = [
  { to: "/ai", label: "Assistant", icon: Sparkles },
  { to: "/settings", label: "Settings", icon: Settings },
];

export function Sidebar() {
  const nav = useNavigate();
  const { pathname } = useLocation();
  const collapsed = useUiStore((s) => s.sidebarCollapsed);
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo, staleTime: 10_000 });
  const next = nextStep(info, pathname);

  const item = (
    page: { to: string; label: string; icon: LucideIcon }, index = "·", right?: React.ReactNode, problem: string | null = null,
  ) => {
    const Icon = page.icon;
    return (
      <button key={page.to} type="button" disabled={!!problem} onClick={() => nav(page.to)}
        title={problem ?? page.label}
        className={cn("nav-item", isOnPage(page, pathname) && "active")}>
        <span className="nav-index">{index}</span>
        <Icon className="nav-ic" />
        <span className="nav-label">{page.label}</span>
        {right}
      </button>
    );
  };

  return (
    <aside className="app-sidebar">
      <div className="side-aurora" aria-hidden />
      <div className="side-scroll">
        <div className="nav-section-label">Analysis</div>
        {STEPS.map((step, i) => item(
          step, `0${i + 1}`,
          step === next ? <span className="nav-next">Next</span>
            : info && step.done(info) ? <span className="nav-done" role="img" aria-label="done" /> : null,
          whyNot(step, info),
        ))}
        <div className="nav-section-label">Tools</div>
        {TOOLS.map((tool) => item(tool))}
      </div>
      {!collapsed && (
        <div className="relative min-w-0 px-3.5 py-2.5 empty:hidden" style={{ borderTop: "1px solid var(--line)" }}>
          <QuickSpectrumViewer />
        </div>
      )}
      {!collapsed && <UpdateBanner />}
    </aside>
  );
}
