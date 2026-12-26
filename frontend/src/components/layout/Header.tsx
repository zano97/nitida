import { Moon, Sun, Monitor, Menu } from "lucide-react";
import { useTheme } from "@/providers/ThemeProvider";
import { useUiStore } from "@/store/uiStore";
import { Logo } from "@/components/brand/Logo";
import { WorkspaceTabs } from "@/components/workspaces/WorkspaceTabs";

export function Header() {
  const { theme, setTheme } = useTheme();
  const toggleSidebar = useUiStore((s) => s.toggleSidebar);
  const start = useUiStore((s) => s.start);     // it has no sidebar
  const collapsed = useUiStore((s) => s.sidebarCollapsed && !s.start);

  const nextTheme = theme === "light" ? "dark" : theme === "dark" ? "system" : "light";
  const ThemeIcon = theme === "light" ? Sun : theme === "dark" ? Moon : Monitor;

  return (
    <header className="app-header">
      <div className="header-aurora" aria-hidden />
      <div
        className="brand-row"
        style={collapsed ? { justifyContent: "center", padding: 0, gap: 0 } : undefined}
      >
        {!start && (
          <button
            className="btn icon sm ghost"
            onClick={toggleSidebar}
            aria-label="Toggle sidebar"
            title="Toggle sidebar"
            type="button"
          >
            <Menu className="h-4 w-4" />
          </button>
        )}
        {!collapsed && <Logo variant="d" size={22} withWordmark showTag />}
      </div>
      <div className="header-right">
        <WorkspaceTabs />
        <span className="divider-v" style={{ height: 18, alignSelf: "center" }} />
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
