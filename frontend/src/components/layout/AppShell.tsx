import { Fragment, useEffect, useLayoutEffect, useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { Header } from "./Header";
import { MapProgressWidget } from "./MapProgressWidget";
import { Sidebar } from "./Sidebar";
import { StepProgress } from "./StepProgress";
import { SplashPage } from "./SplashPage";
import { LoadingOverlay } from "@/components/common/LoadingOverlay";
import { ErrorBoundary } from "@/components/common/ErrorBoundary";
import { StartPage } from "@/pages/StartPage";
import { useAppStore } from "@/store/appStore";
import { useUiStore } from "@/store/uiStore";
import { cn } from "@/lib/utils";

const SPLASH_FLAG = "spectra_splash_shown";

export function AppShell() {
  const start = useUiStore((s) => s.start);
  const collapsed = useUiStore((s) => s.sidebarCollapsed && !s.start);
  const workspaceId = useAppStore((s) => s.workspaceId);
  const [splashDone, setSplashDone] = useState<boolean>(() => {
    if (typeof window === "undefined") return true;
    return sessionStorage.getItem(SPLASH_FLAG) === "1";
  });

  useEffect(() => {
    if (splashDone) sessionStorage.setItem(SPLASH_FLAG, "1");
  }, [splashDone]);

  // The whole window scrolls: without this a page would open where the one before was left. At once,
  // although index.css asks for a smooth scroll: the buttons must not move under the first click.
  const { pathname } = useLocation();
  useLayoutEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: "instant" }); // Its promise is not for React.
  }, [pathname, workspaceId, start]);

  // A cube looks like something to double-click: the second click must not land on the page that opens.
  const [covered, setCovered] = useState(false);
  useEffect(() => {
    if (!start) return;
    return () => {
      setCovered(true);
      setTimeout(() => setCovered(false), 400);
    };
  }, [start]);

  if (!splashDone) {
    const enter = () => {
      useUiStore.setState({ start: true });
      setSplashDone(true);
    };
    return <SplashPage onEnter={enter} />;
  }

  return (
    <div className={cn("app-shell", collapsed && "compact")}>
      <Header />
      {start && <StartPage />}
      {/* Another workspace starts from fresh pages: nothing typed or shown for the old one stays. */}
      <Fragment key={workspaceId}>
        {!start && (
          <>
            <Sidebar />
            <main className="app-main">
              {collapsed && <StepProgress />}
              <div className="page fade-in-brand">
                <div className="page-aurora" />
                {/* A page that fails must not take the other pages with it. */}
                <ErrorBoundary key={pathname}>
                  <Outlet />
                </ErrorBoundary>
              </div>
            </main>
          </>
        )}
        <MapProgressWidget />
      </Fragment>
      {covered && <div className="fixed inset-0 z-50" data-testid="cover" />}
      <LoadingOverlay />
    </div>
  );
}
