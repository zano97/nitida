import { useCallback, useEffect, useState, type ReactNode } from "react";
import { getLicenseStatus, type LicenseStatus } from "@/api/license";
import { ActivationScreen } from "./ActivationScreen";

interface LicenseGateProps {
  children: ReactNode;
}

const STATUS_POLL_MS = 5 * 60 * 1000; // re-check every 5 min

export function LicenseGate({ children }: LicenseGateProps) {
  const [status, setStatus] = useState<LicenseStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const next = await getLicenseStatus();
      setStatus(next);
      setError(null);
    } catch (err) {
      const message =
        (err as { message?: string })?.message ?? "Cannot reach the backend.";
      setError(message);
    }
  }, []);

  useEffect(() => {
    refresh();
    const handle = window.setInterval(refresh, STATUS_POLL_MS);
    return () => window.clearInterval(handle);
  }, [refresh]);

  if (error && !status) {
    return (
      <div
        style={{
          display: "flex",
          height: "100vh",
          alignItems: "center",
          justifyContent: "center",
          flexDirection: "column",
          gap: 8,
          padding: 24,
          textAlign: "center",
        }}
      >
        <h2 style={{ fontSize: 18, fontWeight: 600 }}>Backend unreachable</h2>
        <p style={{ color: "var(--muted-foreground)", fontSize: 13 }}>{error}</p>
        <button onClick={refresh} style={{ marginTop: 12 }}>
          Retry
        </button>
      </div>
    );
  }

  if (!status) {
    return (
      <div
        style={{
          display: "flex",
          height: "100vh",
          alignItems: "center",
          justifyContent: "center",
        }}
      >
        <div style={{ opacity: 0.6 }}>Loading…</div>
      </div>
    );
  }

  if (status.state === "VALID") {
    return <>{children}</>;
  }

  return <ActivationScreen status={status} onActivated={refresh} />;
}
