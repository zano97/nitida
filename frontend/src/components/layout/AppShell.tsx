import { Outlet } from "react-router-dom";
import { Header } from "./Header";
import { Sidebar } from "./Sidebar";
import { StepProgress } from "./StepProgress";
import { LoadingOverlay } from "@/components/common/LoadingOverlay";
import { ErrorBoundary } from "@/components/common/ErrorBoundary";

export function AppShell() {
  return (
    <div className="relative min-h-screen bg-background text-foreground">
      <Header />
      <div className="flex">
        <Sidebar />
        <main className="flex-1 px-4 py-6 lg:px-8 lg:py-8 max-w-[1500px] mx-auto w-full">
          <div className="mb-6">
            <StepProgress />
          </div>
          <ErrorBoundary>
            <Outlet />
          </ErrorBoundary>
        </main>
      </div>
      <LoadingOverlay />
    </div>
  );
}
