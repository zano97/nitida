import { Loader2 } from "lucide-react";
import { Logo } from "@/components/brand/Logo";
import { useUiStore } from "@/store/uiStore";

/** Covers the whole window while nothing can be used: during the installation of an update. */
export function LoadingOverlay() {
  const visible = useUiStore((s) => s.loadingOverlayVisible);
  const text = useUiStore((s) => s.loadingOverlayText);

  if (!visible) return null;

  return (
    <div role="status" className="fixed inset-0 z-[100] flex flex-col items-center justify-center gap-6 bg-background/80 p-8 text-center backdrop-blur-sm animate-fade-in">
      <Logo size={36} />
      <p className="flex items-center gap-3 text-lg font-medium text-foreground">
        <Loader2 className="h-5 w-5 shrink-0 animate-spin" style={{ color: "var(--accent)" }} />
        {text}
      </p>
    </div>
  );
}
