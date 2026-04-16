import { FileText, X, CheckCircle2 } from "lucide-react";
import { cn } from "@/lib/utils";
import { formatBytes } from "@/utils/format";

export interface FilePreviewProps {
  file: File;
  onRemove?: () => void;
  disabled?: boolean;
  /** When true, show a small "ready" success tick next to the size. */
  ready?: boolean;
  className?: string;
}

/**
 * Card showing the currently selected file before / during / after upload.
 * Compact, readable, with a one-click remove button.
 */
export function FilePreview({ file, onRemove, disabled, ready, className }: FilePreviewProps) {
  return (
    <div
      className={cn(
        "flex items-center gap-3 rounded-xl border bg-card px-4 py-3 shadow-sm motion-safe:animate-in motion-safe:fade-in motion-safe:slide-in-from-bottom-1",
        disabled && "opacity-70",
        className,
      )}
    >
      <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
        <FileText className="h-5 w-5" strokeWidth={1.8} />
      </div>

      <div className="min-w-0 flex-1">
        <p className="truncate font-medium" title={file.name}>
          {file.name}
        </p>
        <p className="mt-0.5 flex items-center gap-1.5 text-xs text-muted-foreground">
          <span className="font-mono">{formatBytes(file.size)}</span>
          {ready && (
            <>
              <span aria-hidden>·</span>
              <span className="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-400">
                <CheckCircle2 className="h-3 w-3" /> ready to upload
              </span>
            </>
          )}
        </p>
      </div>

      {onRemove && !disabled && (
        <button
          type="button"
          onClick={onRemove}
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-destructive/10 hover:text-destructive focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-destructive/40"
          aria-label={`Remove ${file.name}`}
        >
          <X className="h-4 w-4" />
        </button>
      )}
    </div>
  );
}
