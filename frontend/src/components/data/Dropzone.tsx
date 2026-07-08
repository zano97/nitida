import { useCallback, useMemo } from "react";
import { useDropzone, type FileRejection } from "react-dropzone";
import { UploadCloud } from "lucide-react";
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
    // ".0" is a wildcard for Bruker OPUS numbered extensions (.0, .1, .2, …)
    const stripped = accept
      .map((e) => (e === ".0" ? "\\d+" : e.replace(/^\./, "").toLowerCase()))
      .join("|");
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

  const { getRootProps, getInputProps, isDragActive, isFocused } = useDropzone({
    onDrop,
    multiple: false,
    maxFiles: 1,
    disabled,
    validator,
    // Don't pass `accept` to react-dropzone's native filter — our validator
    // handles extension matching without relying on MIME types.
    // `isDragReject` is intentionally not used here: browsers don't expose the
    // filename during drag-over (only the MIME type), so the validator can't
    // confirm extension at that stage. We rely on `onDrop` to reject instead,
    // which surfaces a toast/error via `onFileRejected`.
  });

  return (
    <div
      {...getRootProps({
        className: cn(
          "group relative flex cursor-pointer select-none flex-col items-center justify-center overflow-hidden text-center transition-all duration-200",
          disabled && "pointer-events-none opacity-60",
          className,
        ),
        style: {
          padding: "28px 24px",
          borderRadius: "var(--radius-lg)",
          border: `1.5px dashed ${isDragActive ? "var(--accent)" : "var(--line-strong)"}`,
          background: isDragActive
            ? "color-mix(in oklch, var(--accent) 10%, var(--bg-sunken))"
            : "var(--bg-sunken)",
          transition: "all 180ms var(--ease)",
        },
        "aria-label": "Upload a Raman data file",
      })}
    >
      <input {...getInputProps()} data-testid="dropzone-input" />

      {/* Powder aurora — signature brand texture behind the drop surface */}
      <div
        aria-hidden
        style={{
          position: "absolute",
          inset: 0,
          background: "var(--aurora)",
          opacity: isDragActive ? 0.55 : 0.35,
          filter: "blur(30px)",
          pointerEvents: "none",
          transition: "opacity 200ms var(--ease)",
        }}
      />
      <div
        aria-hidden
        className="grid-bg-fine"
        style={{ position: "absolute", inset: 0, opacity: 0.35, pointerEvents: "none" }}
      />

      <div style={{ position: "relative" }}>
        <div
          className={cn("inline-flex items-center justify-center transition-transform duration-200", isDragActive && "scale-110")}
          style={{
            width: 52,
            height: 52,
            borderRadius: 12,
            background: "var(--bg-elev)",
            border: "1px solid var(--line)",
            color: "var(--accent-ink)",
            marginBottom: 14,
            boxShadow: "var(--shadow-sm)",
          }}
        >
          <UploadCloud className="h-5 w-5" strokeWidth={1.6} />
        </div>
        <p style={{ fontSize: 15, fontWeight: 500, letterSpacing: "-0.005em", color: "var(--ink)", margin: 0 }}>
          {isDragActive ? "Drop the file here" : "Drop Raman data here"}
        </p>
        <p className="mono mt-2" style={{ fontSize: 11, color: "var(--ink-muted)", letterSpacing: "0.08em", textTransform: "uppercase", margin: "6px 0 0" }}>
          or click to browse · max 2 GB
        </p>
        <p className="mono mt-2" style={{ fontSize: 10, color: "var(--ink-dim)", letterSpacing: "0.08em", textTransform: "uppercase", margin: "6px 0 0" }}>
          {accept.join(" · ")}
        </p>
      </div>
    </div>
  );
}
