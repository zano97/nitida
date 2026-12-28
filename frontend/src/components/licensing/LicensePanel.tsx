import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { toast } from "sonner";
import { ExternalLink, LogOut, RefreshCw } from "lucide-react";
import { Panel } from "@/components/ui/Panel";
import { Button } from "@/components/ui/button";
import {
  clearLicense,
  customerPortalUrl,
  getLicenseStatus,
  openCustomerPortal,
  type LicenseState,
  type LicenseStatus,
} from "@/api/license";

type StateVariant = "ok" | "warn" | "err" | "muted";

const STATE_PRESENTATION: Record<LicenseState, { label: string; variant: StateVariant }> = {
  VALID: { label: "Active", variant: "ok" },
  GRACE: { label: "Offline", variant: "warn" },
  UNLICENSED: { label: "Unlicensed", variant: "err" },
  EXPIRED: { label: "Expired", variant: "err" },
  REVOKED: { label: "Revoked", variant: "err" },
  NEEDS_RECONNECT: { label: "Reconnect", variant: "warn" },
  DEVICE_LIMIT: { label: "Device limit", variant: "err" },
  INVALID: { label: "Invalid", variant: "err" },
  NOT_NEEDED: { label: "Not needed", variant: "muted" },
};

export function LicensePanel() {
  const [confirming, setConfirming] = useState(false);
  const [working, setWorking] = useState(false);
  const portal = customerPortalUrl();

  const { data, refetch, isFetching } = useQuery<LicenseStatus>({
    queryKey: ["license", "status"],
    queryFn: getLicenseStatus,
    staleTime: 60_000,
  });

  if (!data) {
    return (
      <Panel title="License" sub="Polar">
        <div className="mono" style={{ fontSize: "var(--fs-sm)", color: "var(--ink-muted)" }}>
          loading…
        </div>
      </Panel>
    );
  }

  const presentation = STATE_PRESENTATION[data.state] ?? STATE_PRESENTATION.UNLICENSED;
  if (data.state === "NOT_NEEDED") {
    return (
      <Panel title="License key" right={<span className={`chip ${presentation.variant}`}>{presentation.label}</span>}>
        <p style={{ fontSize: "var(--fs-sm)", color: "var(--ink-muted)", lineHeight: 1.6 }}>
          This copy comes from the source code and needs no license key. Only the installers ask for one, and it is free.
        </p>
      </Panel>
    );
  }
  const rows: Array<[string, React.ReactNode]> = [
    ["Key", data.keyDisplay ? <span className="mono">{data.keyDisplay}</span> : "—"],
    ["Customer", data.customerName ?? "—"],
    ["Email", data.customerEmail ?? "—"],
    ["Valid until", data.expiresAt ?? "—"],
    ["Status", <span className="mono">{data.message}</span>],
  ];

  async function doRemove() {
    try {
      setWorking(true);
      await clearLicense();
      toast.success("License removed — reloading…");
      setTimeout(() => window.location.reload(), 800);
    } catch {
      toast.error("Could not remove the license");
      setWorking(false);
    }
  }

  return (
    <Panel
      title="License"
      sub="Polar"
      right={
        <>
          <span className={`chip ${presentation.variant}`}>{presentation.label}</span>
          <Button
            size="xs"
            variant="ghost"
            type="button"
            onClick={() => refetch()}
            disabled={isFetching}
            title="Re-validate now"
          >
            <RefreshCw size={12} />
          </Button>
        </>
      }
    >
      <div className="mono" style={{ fontSize: "var(--fs-sm)" }}>
        {rows.map(([k, v], i) => (
          <div
            key={k}
            className="flex items-center justify-between"
            style={{
              padding: "10px 0",
              borderBottom: i < rows.length - 1 ? "1px solid var(--line)" : "none",
              gap: 12,
            }}
          >
            <span style={{ color: "var(--ink-muted)" }}>{k}</span>
            <span style={{ color: "var(--ink)", textAlign: "right" }}>{v}</span>
          </div>
        ))}
      </div>

      <div
        style={{
          marginTop: 16,
          paddingTop: 14,
          borderTop: "1px solid var(--line)",
          display: "flex",
          gap: 8,
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
        }}
      >
        {portal ? (
          <Button size="sm" variant="outline" type="button" onClick={() => openCustomerPortal()}>
            <ExternalLink className="mr-1.5 h-3.5 w-3.5" /> My license
          </Button>
        ) : (
          <span />
        )}
        {!confirming ? (
          <Button size="sm" variant="destructive" type="button" onClick={() => setConfirming(true)}>
            <LogOut className="mr-1.5 h-3.5 w-3.5" /> Remove from device
          </Button>
        ) : (
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <span
              className="mono"
              style={{
                fontSize: "var(--fs-xs)",
                color: "var(--ink-muted)",
                letterSpacing: "0.08em",
                textTransform: "uppercase",
              }}
            >
              Confirm?
            </span>
            <Button
              size="sm"
              variant="outline"
              type="button"
              onClick={() => setConfirming(false)}
              disabled={working}
            >
              Cancel
            </Button>
            <Button size="sm" variant="destructive" type="button" onClick={doRemove} disabled={working}>
              {working ? "Removing…" : "Remove key"}
            </Button>
          </div>
        )}
      </div>

      <p
        style={{
          marginTop: 14,
          fontSize: "var(--fs-xs)",
          color: "var(--ink-muted)",
          lineHeight: 1.6,
        }}
      >
        Licenses are issued and managed by Polar. Removing the key from this device frees a seat —
        re-enter it here or on another machine. Manage billing and seats from the customer portal.
      </p>
    </Panel>
  );
}
