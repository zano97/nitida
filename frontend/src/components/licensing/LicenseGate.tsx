import { useCallback, useEffect, useState, type ReactNode } from "react";
import { getLicenseStatus, isAllowed, type LicenseStatus } from "@/api/license";
import { ActivationScreen } from "./ActivationScreen";

interface LicenseGateProps {
  children: ReactNode;
}

// Re-evaluate periodically so a revoke / expiry is picked up within a session
// once the next online recheck is due.
const POLL_MS = 30 * 60 * 1000;

export function LicenseGate({ children }: LicenseGateProps) {
  const [status, setStatus] = useState<LicenseStatus | null>(null);

  const refresh = useCallback(async () => {
    setStatus(await getLicenseStatus());
  }, []);

  useEffect(() => {
    refresh();
    const handle = window.setInterval(refresh, POLL_MS);
    return () => window.clearInterval(handle);
  }, [refresh]);

  if (!status) {
    return (
      <div style={{ display: "flex", height: "100vh", alignItems: "center", justifyContent: "center" }}>
        <div className="mono" style={{ fontSize: "var(--fs-sm)", color: "var(--ink-muted)" }}>
          checking license…
        </div>
      </div>
    );
  }

  if (isAllowed(status.state)) {
    return (
      <>
        {status.state === "GRACE" && (
          <div
            className="mono"
            role="status"
            style={{
              position: "fixed",
              top: 0,
              left: 0,
              right: 0,
              zIndex: 60,
              textAlign: "center",
              padding: "6px 12px",
              fontSize: "var(--fs-xs)",
              letterSpacing: "0.04em",
              color: "var(--accent-ink)",
              background: "var(--accent-tint)",
              borderBottom: "1px solid var(--line)",
            }}
          >
            {status.message}
          </div>
        )}
        {children}
      </>
    );
  }

  return <ActivationScreen key={status.state} status={status} onActivated={refresh} />;
}
