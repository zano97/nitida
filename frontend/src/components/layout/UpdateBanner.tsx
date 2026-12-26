import { AlertTriangle, ArrowUpCircle, Download, Loader2 } from "lucide-react";
import { relaunch } from "@tauri-apps/plugin-process";
import { useUpdater } from "@/hooks/useUpdater";

const CORAL = "#E28165";

/**
 * Compact update banner shown at the bottom of the sidebar. Two-phase flow:
 *
 *   1. "Download update" — downloads in the background while the user
 *      keeps working (progress bar). NO restart happens here.
 *   2. "Install and restart" — only after the download is complete, and ONLY
 *      on an explicit click. The app never restarts by itself: that would end
 *      a map that is still running.
 *
 * An installation that fails has stopped the engine already: only a second try or a restart helps.
 */
export function UpdateBanner() {
  const { version, status, progress, downloaded, error, download, install } = useUpdater();

  if (status === "idle") return null;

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
            The app restarts right away. Your analyses are saved; a map that is still running has to be started again.
          </p>
        </div>
      ) : status === "installing" ? (
        <div className="flex items-center gap-2 font-medium">
          <Loader2 className="h-3.5 w-3.5 animate-spin" style={{ color: CORAL }} />
          <span>Installing and restarting…</span>
        </div>
      ) : status === "error" ? (
        <div role="alert">
          <div className="flex items-center gap-2 font-medium text-destructive">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{downloaded ? "The update could not be installed" : "The download failed"}</span>
          </div>
          <p className="mt-0.5 line-clamp-4 break-words text-muted-foreground" title={error ?? undefined}>{error}</p>
          <button
            type="button"
            onClick={() => void (downloaded ? install() : download())}
            className="mt-2 w-full rounded-md px-3 py-1.5 font-medium text-white transition-[filter] hover:brightness-105"
            style={{ background: CORAL }}
          >
            Try again
          </button>
          {downloaded && (
            <>
              <button type="button" onClick={() => void relaunch()}
                className="mt-1.5 w-full rounded-md border px-3 py-1.5 font-medium transition-colors hover:bg-muted">
                Restart Nitida
              </button>
              <p className="mt-1.5 text-muted-foreground">
                The engine was stopped for the installation: nothing works until one of the two. Your analyses are saved.
              </p>
            </>
          )}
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
