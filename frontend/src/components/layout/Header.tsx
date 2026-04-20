import { Moon, Sun, Monitor, Menu } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { useTheme } from "@/providers/ThemeProvider";
import { getSystemStatus } from "@/api/system";
import { getAIStatus } from "@/api/ai";
import { getDataInfo } from "@/api/data";
import { useUiStore } from "@/store/uiStore";
import { Logo } from "@/components/brand/Logo";

const PIPELINE_STEP_KEYS = ["data", "background", "crop", "fit", "map"] as const;

export function Header() {
  const { theme, setTheme } = useTheme();
  const toggleSidebar = useUiStore((s) => s.toggleSidebar);
  const collapsed = useUiStore((s) => s.sidebarCollapsed);

  const { data: status } = useQuery({
    queryKey: ["system", "status"],
    queryFn: getSystemStatus,
    staleTime: 10 * 60_000,
  });

  const { data: aiStatus } = useQuery({
    queryKey: ["ai", "status"],
    queryFn: getAIStatus,
    staleTime: 30_000,
  });

  const { data: info } = useQuery({
    queryKey: ["data", "info"],
    queryFn: getDataInfo,
    staleTime: 10_000,
  });

  const completedCount = info
    ? [
        info.loaded,
        info.background_subtracted,
        info.has_crop,
        info.has_fit,
        info.has_map_results,
      ].filter(Boolean).length
    : 0;

  const nextTheme = theme === "light" ? "dark" : theme === "dark" ? "system" : "light";
  const ThemeIcon = theme === "light" ? Sun : theme === "dark" ? Moon : Monitor;

  return (
    <header className="app-header">
      <div className="header-aurora" aria-hidden />
      <div
        className="brand-row"
        style={collapsed ? { justifyContent: "center", padding: 0, gap: 0 } : undefined}
      >
        <button
          className="btn icon sm ghost"
          onClick={toggleSidebar}
          aria-label="Toggle sidebar"
          title="Toggle sidebar"
          type="button"
        >
          <Menu className="h-4 w-4" />
        </button>
        {!collapsed && <Logo variant="d" size={22} withWordmark showTag />}
      </div>
      <div className="header-right">
        <span className="chip accent">
          <span className="badge-dot pulse" style={{ background: "var(--accent)", marginRight: 0 }} />
          Session · ramanlab_001
        </span>
        <span className="chip muted" style={{ fontVariantNumeric: "tabular-nums" }}>
          {completedCount}/{PIPELINE_STEP_KEYS.length} steps
        </span>
        {status && (
          <span
            className="chip"
            title={`lmfit ${status.lmfit_available ? "available" : "not installed"} · ${status.cpu_cores} cores`}
          >
            lmfit {status.lmfit_available ? "✓" : "—"} · {status.cpu_cores}c
          </span>
        )}
        {aiStatus && (
          <span
            className={
              "chip " +
              (aiStatus.model_loaded ? "ok" : aiStatus.ollama_available ? "muted" : "muted")
            }
            title="Local AI status"
          >
            AI {aiStatus.model_loaded ? "ready" : aiStatus.ollama_available ? "idle" : "—"}
          </span>
        )}
        <span className="divider-v" style={{ height: 18 }} />
        <button
          className="btn icon sm ghost"
          onClick={() => setTheme(nextTheme)}
          aria-label={`Switch to ${nextTheme} theme`}
          title={`Theme: ${theme}`}
          type="button"
        >
          <ThemeIcon className="h-4 w-4" />
        </button>
      </div>
    </header>
  );
}
