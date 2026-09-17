import { ArrowUpCircle, Download, Loader2, RotateCcw } from "lucide-react";
import { useUpdater } from "@/hooks/useUpdater";

const CORAL = "#E28165";

/**
 * Compact update banner shown at the bottom of the sidebar. Two-phase flow:
 *
 *   1. "Download update" — downloads in the background while the user
 *      keeps working (progress bar). NO restart happens here.
 *   2. "Install and restart" — only after the download is complete, and ONLY
 *      on an explicit click. The app never restarts by itself, so a running
 *      analysis can't be lost mid-session.
 */
export function UpdateBanner() {
  const { available, version, status, progress, download, install } = useUpdater();

  if (!available && status === "idle") return null;

  return (
    <div
      className="m-3 rounded-lg border p-3 text-xs"
      style={{
        borderColor: `${CORAL}66`,
        background: `${CORAL}14`,
      }}
    >
      {status === "downloading" ? (
        <>
          <div className="flex items-center gap-2 font-medium">
            <Loader2 className="h-3.5 w-3.5 animate-spin" style={{ color: CORAL }} />
            <span>Downloading… {progress > 0 ? `${progress}%` : ""}</span>
          </div>
          <div
            className="mt-2 h-1 w-full overflow-hidden rounded-full"
            style={{ background: `${CORAL}33` }}
          >
            <div
              className="h-full rounded-full transition-all"
              style={{ width: `${progress}%`, background: CORAL }}
            />
          </div>
          <p className="mt-1.5 text-muted-foreground">
            You can keep working — no automatic restart.
          </p>
        </>
      ) : status === "ready" ? (
        <div>
          <div className="flex items-center gap-2 font-medium">
            <ArrowUpCircle className="h-4 w-4" style={{ color: CORAL }} />
            <span>Update ready</span>
          </div>
          {version && <div className="mt-0.5 text-muted-foreground">Nitida {version} downloaded</div>}
          <button
            type="button"
            onClick={() => void install()}
            className="mt-2 w-full rounded-md px-3 py-1.5 font-medium text-white transition-[filter] hover:brightness-105"
            style={{ background: CORAL }}
          >
            Install and restart
          </button>
          <p className="mt-1.5 text-muted-foreground">
            The app restarts immediately — save your work first.
          </p>
        </div>
      ) : status === "installing" ? (
        <div className="flex items-center gap-2 font-medium">
          <Loader2 className="h-3.5 w-3.5 animate-spin" style={{ color: CORAL }} />
          <span>Installing and restarting…</span>
        </div>
      ) : status === "error" ? (
        <div>
          <div className="font-medium text-red-600">Update failed</div>
          <button
            type="button"
            onClick={() => void download()}
            className="mt-1 inline-flex items-center gap-1 underline"
          >
            <RotateCcw className="h-3 w-3" /> Retry
          </button>
        </div>
      ) : (
        <div>
          <div className="flex items-center gap-2 font-medium">
            <ArrowUpCircle className="h-4 w-4" style={{ color: CORAL }} />
            <span>Update available</span>
          </div>
          {version && <div className="mt-0.5 text-muted-foreground">Nitida {version}</div>}
          <button
            type="button"
            onClick={() => void download()}
            className="mt-2 inline-flex w-full items-center justify-center gap-1.5 rounded-md px-3 py-1.5 font-medium text-white transition-[filter] hover:brightness-105"
            style={{ background: CORAL }}
          >
            <Download className="h-3.5 w-3.5" /> Download update
          </button>
        </div>
      )}
    </div>
  );
}
