import { useUiStore } from "@/store/uiStore";

export function LoadingOverlay() {
  const visible = useUiStore((s) => s.loadingOverlayVisible);
  const text = useUiStore((s) => s.loadingOverlayText);

  if (!visible) return null;

  return (
    <div className="fixed inset-0 z-[100] flex flex-col items-center justify-center bg-background/80 backdrop-blur-sm animate-fade-in">
      <img
        src="/Loading_page_loop.gif"
        alt="Loading"
        className="w-60 h-auto"
      />
      {text && (
        <p className="mt-4 text-lg font-medium text-foreground animate-pulse">{text}</p>
      )}
    </div>
  );
}
