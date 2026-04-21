import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { toast } from "sonner";
import { Copy, LogOut, RefreshCw } from "lucide-react";
import { Panel } from "@/components/ui/Panel";
import { Button } from "@/components/ui/button";
import {
  deactivateLicense,
  getLicenseStatus,
  type LicenseState,
  type LicenseStatus,
} from "@/api/license";

type StateVariant = "ok" | "warn" | "err" | "muted";

const STATE_PRESENTATION: Record<LicenseState, { label: string; variant: StateVariant }> = {
  VALID: { label: "Active", variant: "ok" },
  NOT_YET_VALID: { label: "Pending", variant: "warn" },
  EXPIRED: { label: "Expired", variant: "err" },
  UNLICENSED: { label: "Unlicensed", variant: "err" },
  WRONG_MACHINE: { label: "Wrong machine", variant: "err" },
  INVALID_SIGNATURE: { label: "Invalid", variant: "err" },
  WRONG_PRODUCT: { label: "Wrong product", variant: "err" },
  MALFORMED: { label: "Malformed", variant: "err" },
};

function daysBetween(fromISO: string, toISO: string): number {
  const ms = new Date(toISO).getTime() - new Date(fromISO).getTime();
  return Math.ceil(ms / 86_400_000);
}

export function LicensePanel() {
  const [confirming, setConfirming] = useState(false);
  const [working, setWorking] = useState(false);

  const { data, refetch, isFetching } = useQuery<LicenseStatus>({
    queryKey: ["license", "status"],
    queryFn: getLicenseStatus,
    staleTime: 60_000,
  });

  if (!data) {
    return (
      <Panel title="License" sub="Activation">
        <div className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
          Loading…
        </div>
      </Panel>
    );
  }

  const presentation = STATE_PRESENTATION[data.state] ?? STATE_PRESENTATION.UNLICENSED;
  const fingerprint = data.fingerprint.replace(/^sha256:/, "");
  const today = new Date().toISOString().slice(0, 10);
  const daysLeft = data.expires_at ? daysBetween(today, data.expires_at) : null;

  const rows: Array<[string, React.ReactNode]> = [
    ["Customer", data.customer_name ?? "—"],
    ["Email", data.customer_email ?? "—"],
    [
      "Valid until",
      data.expires_at ? (
        <>
          {data.expires_at}
          {daysLeft !== null && (
            <span style={{ color: "var(--ink-muted)", marginLeft: 6 }}>
              · {daysLeft} days left
            </span>
          )}
        </>
      ) : (
        "—"
      ),
    ],
    [
      "License ID",
      data.license_id ? <span className="mono">{data.license_id.slice(0, 8)}…</span> : "—",
    ],
    [
      "Machine ID",
      <span className="mono">{fingerprint.slice(0, 16)}…{fingerprint.slice(-4)}</span>,
    ],
  ];

  async function copyDetails() {
    if (!data) return;
    const text = [
      `Spectra license`,
      `Customer: ${data.customer_name ?? "—"} <${data.customer_email ?? "—"}>`,
      `License ID: ${data.license_id ?? "—"}`,
      `State: ${data.state}`,
      `Valid until: ${data.expires_at ?? "—"}`,
      `Machine ID: ${data.fingerprint}`,
    ].join("\n");
    try {
      await navigator.clipboard.writeText(text);
      toast.success("License details copied");
    } catch {
      toast.error("Could not copy to clipboard");
    }
  }

  async function doDeactivate() {
    try {
      setWorking(true);
      await deactivateLicense();
      toast.success("License removed — reloading…");
      setTimeout(() => window.location.reload(), 900);
    } catch (err) {
      const detail = (err as { response?: { data?: { detail?: string } } })?.response?.data
        ?.detail;
      toast.error(detail ?? "Deactivation failed");
      setWorking(false);
    }
  }

  return (
    <Panel
      title="License"
      sub="Activation"
      right={
        <>
          <span className={`chip ${presentation.variant}`}>{presentation.label}</span>
          <Button
            size="xs"
            variant="ghost"
            type="button"
            onClick={() => refetch()}
            disabled={isFetching}
            title="Refresh status"
          >
            <RefreshCw size={12} />
          </Button>
        </>
      }
    >
      <div className="mono" style={{ fontSize: 12 }}>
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
        <Button size="sm" variant="outline" type="button" onClick={copyDetails}>
          <Copy className="mr-1.5 h-3.5 w-3.5" /> Copy details
        </Button>
        {!confirming ? (
          <Button
            size="sm"
            variant="destructive"
            type="button"
            onClick={() => setConfirming(true)}
          >
            <LogOut className="mr-1.5 h-3.5 w-3.5" /> Deactivate
          </Button>
        ) : (
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <span
              className="mono"
              style={{
                fontSize: 11,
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
            <Button
              size="sm"
              variant="destructive"
              type="button"
              onClick={doDeactivate}
              disabled={working}
            >
              {working ? "Removing…" : "Remove license"}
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
        Deactivating removes the license from this computer. Use it when moving Spectra to
        another workstation, or to re-enter a different license key.
      </p>
    </Panel>
  );
}
