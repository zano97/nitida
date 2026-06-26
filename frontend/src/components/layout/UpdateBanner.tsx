import { ArrowUpCircle, Loader2 } from "lucide-react";
import { useUpdater } from "@/hooks/useUpdater";

const CORAL = "#E28165";

/**
 * Compact update banner shown at the bottom of the sidebar. Renders nothing
 * until the updater finds a newer version; then offers a one-click
 * download → install → relaunch (with a progress bar). Brand coral accent.
 */
export function UpdateBanner() {
  const { available, version, status, progress, install } = useUpdater();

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
            <span>Aggiornamento… {progress > 0 ? `${progress}%` : ""}</span>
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
        </>
      ) : status === "installed" ? (
        <div className="flex items-center gap-2 font-medium">
          <Loader2 className="h-3.5 w-3.5 animate-spin" style={{ color: CORAL }} />
          <span>Riavvio…</span>
        </div>
      ) : status === "error" ? (
        <div>
          <div className="font-medium text-red-600">Aggiornamento non riuscito</div>
          <button type="button" onClick={() => void install()} className="mt-1 underline">
            Riprova
          </button>
        </div>
      ) : (
        <div>
          <div className="flex items-center gap-2 font-medium">
            <ArrowUpCircle className="h-4 w-4" style={{ color: CORAL }} />
            <span>Aggiornamento disponibile</span>
          </div>
          {version && <div className="mt-0.5 text-muted-foreground">Nitida {version}</div>}
          <button
            type="button"
            onClick={() => void install()}
            className="mt-2 w-full rounded-md px-3 py-1.5 font-medium text-white transition-[filter] hover:brightness-105"
            style={{ background: CORAL }}
          >
            Installa e riavvia
          </button>
        </div>
      )}
    </div>
  );
}
