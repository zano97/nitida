import { useState } from "react";
import { ArrowRight, ExternalLink } from "lucide-react";
import {
  activateAndStore,
  customerPortalUrl,
  isAllowed,
  openCustomerPortal,
  openFreeLicense,
  type LicenseState,
  type LicenseStatus,
} from "@/api/license";

interface ActivationScreenProps {
  status: LicenseStatus;
  /** Looks at the stored key again: after a new one was entered, or when there may be a connection. */
  onActivated: () => void;
}

const LICENSING_EMAIL =
  (import.meta.env.VITE_LICENSING_EMAIL as string | undefined) ?? "support.nitida@gmail.com";

// Eyebrow + lead per gate state. Voice: precise, honest, one line.
const COPY: Record<LicenseState, { eyebrow: string; lead: string }> = {
  VALID: { eyebrow: "License · Active", lead: "License active." },
  GRACE: { eyebrow: "License · Offline", lead: "Reconnect soon to keep your license active." },
  UNLICENSED: {
    eyebrow: "Activation · Required",
    lead: "Enter your license key to unlock Nitida. No key yet? It is free: you pay what you want, even nothing.",
  },
  EXPIRED: {
    eyebrow: "License · Expired",
    lead: "This license key has expired. Get a new one for free, or renew your plan in the customer portal.",
  },
  REVOKED: {
    eyebrow: "License · Revoked",
    lead: "This license key is no longer valid, as happens when a plan ends. Get a new one for free, or write to us.",
  },
  NEEDS_RECONNECT: {
    eyebrow: "License · Reconnect",
    lead: "Nitida needs to go online to re-validate this license. Connect and try again.",
  },
  DEVICE_LIMIT: {
    eyebrow: "License · Device limit",
    lead: "This license has reached its device limit. Free a seat in the portal, then re-activate.",
  },
  INVALID: {
    eyebrow: "Activation · Invalid",
    lead: "That key wasn't recognized for this product. Check it and try again.",
  },
  NOT_NEEDED: { eyebrow: "License · Not needed", lead: "This copy needs no license key." },
};

/** The states in which a new key is the way on. */
const NEEDS_A_KEY: ReadonlySet<LicenseState> = new Set(["UNLICENSED", "EXPIRED", "REVOKED", "INVALID"]);

export function ActivationScreen({ status, onActivated }: ActivationScreenProps) {
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<LicenseStatus>(status);
  const copy = COPY[result.state] ?? COPY.UNLICENSED;
  const portal = customerPortalUrl();

  async function handleActivate() {
    if (!key.trim() || busy) return;
    setBusy(true);
    try {
      const next = await activateAndStore(key);
      setResult(next);
      if (isAllowed(next.state)) onActivated();
    } finally {
      setBusy(false);
    }
  }

  return (
    <div
      style={{
        position: "relative",
        minHeight: "100vh",
        overflow: "hidden",
        background: "var(--bg)",
        color: "var(--ink)",
        fontFamily: "var(--font-sans)",
      }}
    >
      {/* Aurora atmosphere — blurred, never sharp (brand book ch. 05). */}
      <div
        aria-hidden
        style={{
          position: "absolute",
          inset: 0,
          background: "var(--aurora-soft)",
          filter: "blur(48px) saturate(1.05)",
          opacity: 0.55,
          pointerEvents: "none",
        }}
      />

      {/* Top bar — wordmark + state eyebrow */}
      <div
        style={{
          position: "relative",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "22px 32px",
          borderBottom: "1px solid var(--line)",
          zIndex: 1,
        }}
      >
        <div
          style={{
            fontFamily: "var(--font-serif)",
            fontWeight: 400,
            fontSize: 22,
            letterSpacing: "-0.01em",
            color: "var(--ink)",
          }}
        >
          Nitida<span style={{ color: "var(--accent)" }}>.</span>
        </div>
        <div className="eyebrow">{copy.eyebrow}</div>
      </div>

      {/* Content */}
      <div
        style={{
          position: "relative",
          display: "grid",
          gridTemplateColumns: "minmax(0, 1.1fr) minmax(0, 1fr)",
          gap: 56,
          maxWidth: 1100,
          margin: "0 auto",
          padding: "64px 32px 96px",
          alignItems: "start",
          zIndex: 1,
        }}
      >
        {/* Left — hero */}
        <div>
          <div className="eyebrow" style={{ marginBottom: 14 }}>
            Raman Spectroscopy · Analysis Suite
          </div>
          <h1
            style={{
              fontFamily: "var(--font-serif)",
              fontWeight: 400,
              fontSize: "clamp(40px, 5vw, 64px)",
              lineHeight: 1.02,
              letterSpacing: "-0.02em",
              margin: 0,
              color: "var(--ink)",
            }}
          >
            Activate <em style={{ fontStyle: "italic", color: "var(--accent-ink)" }}>Nitida</em>
            <span style={{ color: "var(--accent)" }}>.</span>
          </h1>
          <p
            style={{
              maxWidth: 460,
              margin: "22px 0 0",
              color: "var(--ink-muted)",
              fontSize: "var(--fs-md)",
              lineHeight: 1.6,
            }}
          >
            {copy.lead}
          </p>
        </div>

        {/* Right — key entry */}
        <div
          className="panel"
          style={{
            background: "var(--panel-bg)",
            border: "1px solid var(--panel-line)",
            borderRadius: 12,
            padding: 24,
          }}
        >
          <label
            className="eyebrow"
            htmlFor="license-key"
            style={{ display: "block", marginBottom: 8 }}
          >
            License key
          </label>
          <input
            id="license-key"
            className="input mono"
            value={key}
            onChange={(e) => setKey(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && handleActivate()}
            placeholder="NITIDA-XXXX-XXXX-XXXX"
            autoFocus
            spellCheck={false}
            autoCorrect="off"
            autoCapitalize="off"
            style={{
              width: "100%",
              fontFamily: "var(--font-mono)",
              fontSize: "var(--fs-base)",
              padding: "10px 12px",
              borderRadius: 8,
              border: "1px solid var(--line-strong)",
              background: "var(--bg-elev)",
              color: "var(--ink)",
              letterSpacing: "0.04em",
            }}
          />

          {/* Honest one-line status in mono (brand voice: never "oops"). */}
          {!isAllowed(result.state) && result.state !== "UNLICENSED" && (
            <div
              className="mono"
              style={{
                marginTop: 10,
                fontSize: "var(--fs-xs)",
                color: "var(--viz-4)",
                letterSpacing: "0.02em",
              }}
            >
              {result.message}
            </div>
          )}

          <button
            type="button"
            className="btn accent"
            onClick={handleActivate}
            disabled={busy || !key.trim()}
            style={{
              marginTop: 16,
              width: "100%",
              display: "inline-flex",
              alignItems: "center",
              justifyContent: "center",
              gap: 8,
              opacity: busy || !key.trim() ? 0.6 : 1,
            }}
          >
            {busy ? "Validating…" : "Activate"} <ArrowRight size={15} />
          </button>

          {status.state === "NEEDS_RECONNECT" && (
            <button type="button" className="btn block" onClick={onActivated} style={{ marginTop: 10 }}>
              Try again with the saved key
            </button>
          )}

          {NEEDS_A_KEY.has(result.state) && (
            <button type="button" className="btn block" onClick={() => void openFreeLicense()} style={{ marginTop: 10 }}>
              Get your free license <ExternalLink size={14} />
            </button>
          )}

          <div
            style={{
              marginTop: 18,
              paddingTop: 16,
              borderTop: "1px solid var(--line)",
              display: "flex",
              flexDirection: "column",
              gap: 10,
            }}
          >
            {portal && (
              <button
                type="button"
                onClick={() => openCustomerPortal()}
                className="mono"
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 6,
                  background: "none",
                  border: "none",
                  padding: 0,
                  cursor: "pointer",
                  color: "var(--ink-2)",
                  fontSize: "var(--fs-xs)",
                  letterSpacing: "0.04em",
                }}
              >
                My license · customer portal <ExternalLink size={12} />
              </button>
            )}
            <a
              href={`mailto:${LICENSING_EMAIL}?subject=Nitida%20license%20help`}
              className="mono"
              style={{
                color: "var(--ink-muted)",
                fontSize: "var(--fs-xs)",
                letterSpacing: "0.04em",
                textDecoration: "none",
              }}
            >
              Need help? {LICENSING_EMAIL}
            </a>
          </div>
        </div>
      </div>

      {/* Footer */}
      <div
        className="mono"
        style={{
          position: "relative",
          display: "flex",
          justifyContent: "space-between",
          padding: "16px 32px",
          fontSize: "var(--fs-xxs)",
          color: "var(--ink-dim)",
          borderTop: "1px solid var(--line)",
          zIndex: 1,
        }}
      >
        <span>Local-first · No telemetry</span>
        <span>Nitida · v{import.meta.env.VITE_APP_VERSION}</span>
      </div>
    </div>
  );
}
