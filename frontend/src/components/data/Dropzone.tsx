import { useCallback, useMemo } from "react";
import { useDropzone, type FileRejection } from "react-dropzone";
import { UploadCloud, FileWarning } from "lucide-react";
import { cn } from "@/lib/utils";

export type DropzoneState = "idle" | "uploading" | "disabled";

export interface DropzoneProps {
  onFileAccepted: (file: File) => void;
  onFileRejected?: (reason: string) => void;
  /** Allowed file extensions including the dot, e.g. [".txt", ".csv", ".dat"]. */
  accept?: string[];
  state?: DropzoneState;
  className?: string;
}

/**
 * Modern drag-and-drop zone built on top of `react-dropzone`.
 *
 * Visual states (handled via Tailwind class swaps so React owns the state,
 * not the DOM — unlike the previous hand-rolled version in DataPage):
 *   - idle              → neutral dashed border, subtle primary tint
 *   - drag-over (accept) → primary border + slight lift + icon pulse
 *   - drag-over (reject) → destructive border + clear warning message
 *   - uploading/disabled → dimmed and non-interactive
 *
 * File validation intentionally ignores MIME type because `.dat` files in
 * Raman spectroscopy rarely have a canonical MIME registered by the OS.
 * We match the filename extension only.
 */
export function Dropzone({
  onFileAccepted,
  onFileRejected,
  accept = [".txt", ".csv", ".dat"],
  state = "idle",
  className,
}: DropzoneProps) {
  const disabled = state === "uploading" || state === "disabled";

  const extPattern = useMemo(() => {
    const stripped = accept.map((e) => e.replace(/^\./, "").toLowerCase()).join("|");
    return new RegExp(`\\.(${stripped})$`, "i");
  }, [accept]);

  const validator = useCallback(
    (file: File) => {
      if (!extPattern.test(file.name)) {
        return {
          code: "file-invalid-extension",
          message: `Only ${accept.join(", ")} files are supported`,
        };
      }
      return null;
    },
    [extPattern, accept],
  );

  const onDrop = useCallback(
    (accepted: File[], rejections: FileRejection[]) => {
      if (rejections.length > 0) {
        const first = rejections[0];
        // Aggregate multi-file drop to a single, clearer message
        if (rejections.length > 1 || rejections[0].errors.some((e) => e.code === "too-many-files")) {
          onFileRejected?.("Please drop one file at a time");
        } else {
          onFileRejected?.(first.errors[0]?.message ?? "File rejected");
        }
        return;
      }
      if (accepted.length > 0) {
        onFileAccepted(accepted[0]);
      }
    },
    [onFileAccepted, onFileRejected],
  );

  const { getRootProps, getInputProps, isDragActive, isDragReject, isFocused } = useDropzone({
    onDrop,
    multiple: false,
    maxFiles: 1,
    disabled,
    validator,
    // Don't pass `accept` to react-dropzone's native filter — our validator
    // handles extension matching without relying on MIME types.
  });

  return (
    <div
      {...getRootProps({
        className: cn(
          "group relative flex min-h-[220px] cursor-pointer select-none flex-col items-center justify-center overflow-hidden rounded-2xl border-2 border-dashed px-6 py-10 text-center transition-all duration-200 motion-safe:animate-in motion-safe:fade-in",
          // Base palette
          !isDragActive && !isDragReject && "border-primary/30 bg-gradient-to-b from-primary/5 to-primary/10 hover:border-primary/60 hover:from-primary/10 hover:to-primary/15 hover:shadow-sm",
          // Drag accept
          isDragActive && !isDragReject && "border-primary bg-primary/15 scale-[1.01] shadow-md",
          // Drag reject
          isDragReject && "border-destructive bg-destructive/10",
          // Focus-visible ring for keyboard users
          isFocused && "ring-2 ring-primary/50 ring-offset-2 ring-offset-background",
          // Disabled
          disabled && "pointer-events-none opacity-60",
          className,
        ),
        "aria-label": "Upload a Raman data file",
      })}
    >
      <input {...getInputProps()} data-testid="dropzone-input" />

      {/* Decorative gradient ring that pulses gently while idle */}
      <div
        aria-hidden
        className={cn(
          "pointer-events-none absolute inset-0 rounded-2xl opacity-0 transition-opacity duration-300",
          !isDragActive && !disabled && "group-hover:opacity-100",
        )}
        style={{
          background:
            "radial-gradient(600px circle at var(--x, 50%) var(--y, 50%), hsl(var(--primary) / 0.08), transparent 40%)",
        }}
      />

      {isDragReject ? (
        <>
          <FileWarning className="mb-3 h-10 w-10 text-destructive" />
          <p className="text-base font-semibold text-destructive">Unsupported file type</p>
          <p className="mt-1 text-xs text-destructive/80">
            Only {accept.join(", ")} files are accepted
          </p>
        </>
      ) : (
        <>
          <div
            className={cn(
              "mb-3 flex h-14 w-14 items-center justify-center rounded-full bg-primary/10 transition-all duration-200",
              isDragActive ? "scale-110 bg-primary/20" : "group-hover:scale-105 motion-safe:animate-[pulse_3s_ease-in-out_infinite]",
            )}
          >
            <UploadCloud
              className={cn(
                "h-7 w-7 text-primary transition-transform duration-200",
                isDragActive && "scale-110",
              )}
              strokeWidth={1.8}
            />
          </div>
          <p className="text-base font-semibold tracking-tight">
            {isDragActive ? "Drop the file here" : "Drag & drop your file here"}
          </p>
          <p className="mt-1 text-sm text-muted-foreground">
            or <span className="font-medium text-primary underline-offset-4 group-hover:underline">click to browse</span> your computer
          </p>
          <p className="mt-4 text-xs text-muted-foreground/80">
            Supports {accept.join(" · ")} · any file size
          </p>
        </>
      )}
    </div>
  );
}
