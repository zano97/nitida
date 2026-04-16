import { Moon, Sun, Monitor, Bot, Activity, Menu } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useTheme } from "@/providers/ThemeProvider";
import { useQuery } from "@tanstack/react-query";
import { getSystemStatus } from "@/api/system";
import { getAIStatus } from "@/api/ai";
import { useUiStore } from "@/store/uiStore";

export function Header() {
  const { theme, setTheme } = useTheme();
  const toggleSidebar = useUiStore((s) => s.toggleSidebar);

  const { data: status } = useQuery({
    queryKey: ["system", "status"],
    queryFn: getSystemStatus,
    staleTime: 10 * 60_000, // 10 minutes
  });

  const { data: aiStatus } = useQuery({
    queryKey: ["ai", "status"],
    queryFn: getAIStatus,
    staleTime: 30_000,
  });

  const nextTheme = theme === "light" ? "dark" : theme === "dark" ? "system" : "light";
  const ThemeIcon = theme === "light" ? Sun : theme === "dark" ? Moon : Monitor;

  return (
    <header className="sticky top-0 z-40 flex h-16 items-center gap-4 border-b border-border bg-background/80 px-4 backdrop-blur-md lg:px-6">
      <Button
        variant="ghost"
        size="icon"
        className="lg:hidden"
        onClick={toggleSidebar}
        aria-label="Toggle sidebar"
      >
        <Menu className="h-5 w-5" />
      </Button>

      <div className="flex items-center gap-2">
        <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-blue-500 to-purple-500 shadow-lg">
          <svg className="h-5 w-5 text-white" viewBox="0 0 24 24" fill="none">
            <path
              d="M3 18 Q6 8, 9 18 T15 18 T21 18"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </div>
        <div className="hidden flex-col sm:flex">
          <h1 className="text-sm font-semibold leading-none">RamanLab Pro</h1>
          <p className="text-xs text-muted-foreground">v{import.meta.env.VITE_APP_VERSION}</p>
        </div>
      </div>

      <div className="ml-auto flex items-center gap-2">
        {status && (
          <div className="hidden items-center gap-1.5 rounded-md bg-muted px-2.5 py-1 text-xs md:flex">
            <Activity className="h-3 w-3 text-green-500" />
            <span className="text-muted-foreground">
              lmfit: {status.lmfit_available ? "\u2713" : "\u2014"} · AI:{" "}
              {status.ai_available ? "\u2713" : "\u2014"} · {status.cpu_cores} cores
            </span>
          </div>
        )}
        {aiStatus && (
          <div
            className={`hidden items-center gap-1.5 rounded-md px-2.5 py-1 text-xs md:flex ${
              aiStatus.model_loaded
                ? "bg-green-500/10 text-green-700 dark:text-green-300"
                : aiStatus.ollama_available
                  ? "bg-muted text-muted-foreground"
                  : "bg-muted text-muted-foreground/60"
            }`}
          >
            <Bot className="h-3 w-3" />
            <span>
              {aiStatus.model_loaded
                ? "AI: ready"
                : aiStatus.ollama_available
                  ? "AI: idle"
                  : "AI: \u2014"}
            </span>
          </div>
        )}
        <Button
          variant="ghost"
          size="icon"
          onClick={() => setTheme(nextTheme)}
          aria-label={`Switch to ${nextTheme} theme`}
        >
          <ThemeIcon className="h-4 w-4" />
        </Button>
      </div>
    </header>
  );
}
