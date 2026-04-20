import { useState, useEffect } from "react";
import { Outlet } from "react-router-dom";
import { Header } from "./Header";
import { Sidebar } from "./Sidebar";
import { StepProgress } from "./StepProgress";
import { SplashPage } from "./SplashPage";
import { LoadingOverlay } from "@/components/common/LoadingOverlay";
import { ErrorBoundary } from "@/components/common/ErrorBoundary";
import { useUiStore } from "@/store/uiStore";
import { cn } from "@/lib/utils";

const SPLASH_FLAG = "spectra_splash_shown";

export function AppShell() {
  const collapsed = useUiStore((s) => s.sidebarCollapsed);
  const [splashDone, setSplashDone] = useState<boolean>(() => {
    if (typeof window === "undefined") return true;
    return sessionStorage.getItem(SPLASH_FLAG) === "1";
  });

  useEffect(() => {
    if (splashDone) sessionStorage.setItem(SPLASH_FLAG, "1");
  }, [splashDone]);

  if (!splashDone) {
    return <SplashPage onEnter={() => setSplashDone(true)} />;
  }

  return (
    <div className={cn("app-shell", collapsed && "compact")}>
      <Header />
      <Sidebar />
      <main className="app-main">
        <StepProgress />
        <div className="page fade-in-brand">
          <div className="page-aurora" />
          <ErrorBoundary>
            <Outlet />
          </ErrorBoundary>
        </div>
      </main>
      <LoadingOverlay />
    </div>
  );
}
