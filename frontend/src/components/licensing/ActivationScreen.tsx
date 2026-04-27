import { useCallback, useState, type ReactNode } from "react";
import { useDropzone } from "react-dropzone";
import { toast } from "sonner";
import { ArrowRight, ChevronLeft, Download, FolderOpen, Mail, Upload } from "lucide-react";
import {
  downloadActivationRequest,
  installLicense,
  revealInFolder,
  type LicenseStatus,
} from "@/api/license";

type Step = "info" | "form" | "sent" | "upload";

interface ActivationScreenProps {
  status: LicenseStatus;
  onActivated: () => void;
}

const LICENSING_EMAIL =
  (import.meta.env.VITE_LICENSING_EMAIL as string | undefined) ??
  "licensing@spectra.lab";

const STATE_COPY: Record<LicenseStatus["state"], { eyebrow: string; lead: string }> = {
  VALID: { eyebrow: "License · Active", lead: "License active." },
  UNLICENSED: {
    eyebrow: "Activation · Required",
    lead: "This workstation has no license installed. Activate Spectra to continue.",
  },
  EXPIRED: {
    eyebrow: "License · Expired",
    lead: "Your license has expired. Contact the vendor to renew.",
  },
  NOT_YET_VALID: {
    eyebrow: "License · Pending",
    lead: "This license is not active yet.",
  },
  WRONG_MACHINE: {
    eyebrow: "License · Wrong machine",
    lead: "This license is bound to a different workstation. Request a new activation for this machine.",
  },
  INVALID_SIGNATURE: {
    eyebrow: "License · Invalid",
    lead: "The license file is corrupt or tampered with. Upload the original file.",
  },
  WRONG_PRODUCT: {
    eyebrow: "License · Wrong product",
    lead: "This license is for a different product.",
  },
  MALFORMED: {
    eyebrow: "License · Malformed",
    lead: "The license file is malformed.",
  },
};

export function ActivationScreen({ status, onActivated }: ActivationScreenProps) {
  const [step, setStep] = useState<Step>("info");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [organization, setOrganization] = useState("");
  const [licenseText, setLicenseText] = useState("");
  const [busy, setBusy] = useState(false);
  const [savedPath, setSavedPath] = useState<string | null>(null);
  const [savedFilename, setSavedFilename] = useState<string | null>(null);

  const fingerprint = status.fingerprint.replace(/^sha256:/, "");
  const copy = STATE_COPY[status.state] ?? STATE_COPY.UNLICENSED;

  async function handleGenerateRequest() {
    if (!name.trim() || !email.trim()) {
      toast.error("Name and email are required");
      return;
    }
    try {
      setBusy(true);
      const result = await downloadActivationRequest({
        name: name.trim(),
        email: email.trim(),
        organization: organization.trim() || undefined,
      });
      setSavedPath(result.path);
      setSavedFilename(result.filename);
      toast.success(`Saved to ${result.path}`);
      setStep("sent");
    } catch (err) {
      const detail = (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail;
      toast.error(detail ?? "Failed to generate request file");
    } finally {
      setBusy(false);
    }
  }

  async function handleRevealInFolder() {
    if (!savedPath) return;
    try {
      await revealInFolder(savedPath);
    } catch {
      toast.error("Could not open file location");
    }
  }

  async function handleInstall() {
    if (!licenseText.trim()) {
      toast.error("Paste or upload the license file");
      return;
    }
    try {
      setBusy(true);
      const result = await installLicense(licenseText);
      if (result.success) {
        toast.success("License activated");
        onActivated();
      } else {
        toast.error(result.message ?? "Invalid license");
      }
    } catch (err) {
      const detail = (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail;
      toast.error(detail ?? "Install failed");
    } finally {
      setBusy(false);
    }
  }

  const onDropLicense = useCallback(async (accepted: File[], rejected: unknown[]) => {
    if (rejected.length > 0) {
      toast.error("Only .lic or .txt files are accepted");
      return;
    }
    const file = accepted[0];
    if (!file) return;
    try {
      const text = await file.text();
      setLicenseText(text);
      toast.success(`Loaded ${file.name}`);
    } catch {
      toast.error("Could not read file");
    }
  }, []);

  const {
    getRootProps: getLicenseDropProps,
    getInputProps: getLicenseInputProps,
    isDragActive: isLicenseDragActive,
    isDragReject: isLicenseDragReject,
  } = useDropzone({
    onDrop: onDropLicense,
    multiple: false,
    accept: {
      "text/plain": [".lic", ".txt"],
      "application/octet-stream": [".lic"],
    },
  });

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
      {/* Aurora backdrop — per brand, blurred photonic dust, never sharp */}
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

      {/* Top bar — wordmark on the left, eyebrow on the right */}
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
          Spectra<span style={{ color: "var(--accent)" }}>.</span>
        </div>
        <div className="eyebrow">{copy.eyebrow}</div>
      </div>

      {/* Content grid — left column is the brand statement, right column is the flow */}
      <div
        style={{
          position: "relative",
          display: "grid",
          gridTemplateColumns: "minmax(0, 1.1fr) minmax(0, 1fr)",
          gap: 56,
          maxWidth: 1200,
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
              fontSize: "clamp(42px, 5.5vw, 68px)",
              lineHeight: 1.02,
              letterSpacing: "-0.02em",
              margin: 0,
              color: "var(--ink)",
            }}
          >
            Activate <em style={{ fontStyle: "italic", color: "var(--accent-ink)" }}>Spectra</em>
            <span style={{ color: "var(--accent)" }}>.</span>
          </h1>
          <p
            style={{
              maxWidth: 480,
              margin: "22px 0 0",
              color: "var(--ink-muted)",
              fontSize: "var(--fs-md)",
              lineHeight: 1.6,
            }}
          >
            {copy.lead}
          </p>

          <div style={{ marginTop: 36, display: "flex", flexDirection: "column", gap: 10 }}>
            <FingerprintTag fingerprint={fingerprint} />
            <TimelineHint step={step} />
          </div>
        </div>

        {/* Right — flow card */}
        <div
          style={{
            background: "var(--bg-elev)",
            border: "1px solid var(--panel-line)",
            borderRadius: "var(--radius-lg)",
            boxShadow: "var(--shadow-md)",
            padding: 28,
          }}
        >
          {step === "info" && (
            <Section
              eyebrow="Step 01 · Overview"
              title="Three offline steps"
              body={
                <>
                  <ol
                    style={{
                      paddingLeft: 18,
                      margin: "0 0 22px",
                      fontSize: "var(--fs-base)",
                      lineHeight: 1.7,
                      color: "var(--ink-2)",
                    }}
                  >
                    <li>Fill a short form with your details.</li>
                    <li>Download a request file and email it to the vendor.</li>
                    <li>Receive the license file by email, then upload it here.</li>
                  </ol>
                </>
              }
              primary={
                <button
                  className="btn accent"
                  type="button"
                  onClick={() => setStep("form")}
                >
                  Request activation <ArrowRight size={14} />
                </button>
              }
              secondary={
                status.state !== "UNLICENSED" ? (
                  <button
                    className="btn"
                    type="button"
                    onClick={() => setStep("upload")}
                  >
                    I already have a license file
                  </button>
                ) : null
              }
            />
          )}

          {step === "form" && (
            <Section
              eyebrow="Step 02 · Your details"
              title="Who are we issuing this to?"
              body={
                <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                  <Field
                    label="Full name"
                    required
                    value={name}
                    onChange={setName}
                    placeholder="John Doe"
                    autoFocus
                  />
                  <Field
                    label="Email"
                    required
                    value={email}
                    onChange={setEmail}
                    type="email"
                    placeholder="john@example.com"
                  />
                  <Field
                    label="Organization"
                    value={organization}
                    onChange={setOrganization}
                    placeholder="Lab XYZ · optional"
                  />
                </div>
              }
              primary={
                <button
                  className="btn accent"
                  type="button"
                  disabled={busy}
                  onClick={handleGenerateRequest}
                >
                  {busy ? "Generating…" : "Download request"} <Download size={14} />
                </button>
              }
              secondary={
                <button
                  className="btn ghost"
                  type="button"
                  disabled={busy}
                  onClick={() => setStep("info")}
                >
                  <ChevronLeft size={14} /> Back
                </button>
              }
            />
          )}

          {step === "sent" && (
            <Section
              eyebrow="Step 03 · Email the vendor"
              title="Send the request file"
              body={
                <>
                  <p
                    style={{
                      margin: "0 0 14px",
                      fontSize: "var(--fs-base)",
                      color: "var(--ink-2)",
                      lineHeight: 1.6,
                    }}
                  >
                    <span className="mono">{savedFilename ?? "spectra_activation_request.json"}</span>{" "}
                    has been saved to:
                  </p>
                  {savedPath && (
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 10,
                        padding: "12px 14px",
                        background: "var(--bg-sunken)",
                        border: "1px solid var(--line)",
                        borderRadius: "var(--radius-md)",
                        marginBottom: 14,
                        wordBreak: "break-all",
                      }}
                    >
                      <span
                        className="mono"
                        style={{
                          fontSize: "var(--fs-sm)",
                          color: "var(--ink)",
                          flex: 1,
                        }}
                      >
                        {savedPath}
                      </span>
                      <button
                        type="button"
                        onClick={handleRevealInFolder}
                        className="btn ghost"
                        title="Show in Finder/Explorer"
                        style={{
                          display: "inline-flex",
                          alignItems: "center",
                          gap: 6,
                          padding: "6px 10px",
                          fontSize: "var(--fs-sm)",
                          whiteSpace: "nowrap",
                        }}
                      >
                        <FolderOpen size={14} /> Show
                      </button>
                    </div>
                  )}
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 10,
                      padding: "12px 14px",
                      background: "var(--bg-sunken)",
                      border: "1px solid var(--line)",
                      borderRadius: "var(--radius-md)",
                      marginBottom: 14,
                    }}
                  >
                    <Mail size={14} style={{ color: "var(--ink-muted)" }} />
                    <a
                      href={`mailto:${LICENSING_EMAIL}?subject=Spectra%20activation%20request&body=Please%20find%20attached%20my%20spectra_activation_request.json.`}
                      className="mono"
                      style={{
                        fontSize: "var(--fs-sm)",
                        color: "var(--ink)",
                        textDecoration: "none",
                      }}
                    >
                      {LICENSING_EMAIL}
                    </a>
                  </div>
                  <p
                    style={{
                      margin: 0,
                      fontSize: "var(--fs-sm)",
                      color: "var(--ink-muted)",
                      lineHeight: 1.6,
                    }}
                  >
                    You will receive a <span className="mono">.lic</span> file. Upload it on the next step.
                  </p>
                </>
              }
              primary={
                <button className="btn accent" type="button" onClick={() => setStep("upload")}>
                  I received the file <ArrowRight size={14} />
                </button>
              }
              secondary={
                <button
                  className="btn ghost"
                  type="button"
                  onClick={() => setStep("form")}
                >
                  <ChevronLeft size={14} /> Edit details
                </button>
              }
            />
          )}

          {step === "upload" && (
            <Section
              eyebrow="Step 04 · Install"
              title="Upload the license file"
              body={
                <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                  <div>
                    <div className="eyebrow" style={{ marginBottom: 6 }}>
                      License file · .lic
                    </div>
                    <div
                      {...getLicenseDropProps()}
                      style={{
                        display: "flex",
                        flexDirection: "column",
                        alignItems: "center",
                        justifyContent: "center",
                        gap: 6,
                        padding: "22px 16px",
                        textAlign: "center",
                        fontFamily: "var(--font-mono)",
                        fontSize: "var(--fs-xxs)",
                        letterSpacing: "0.12em",
                        textTransform: "uppercase",
                        color: isLicenseDragReject
                          ? "var(--viz-err, #b91c1c)"
                          : "var(--ink-muted)",
                        background: isLicenseDragActive
                          ? "color-mix(in oklch, var(--accent) 10%, var(--bg-sunken))"
                          : "var(--bg-sunken)",
                        border: `1px dashed ${
                          isLicenseDragActive
                            ? "var(--accent)"
                            : "var(--line-strong)"
                        }`,
                        borderRadius: "var(--radius-md)",
                        cursor: "pointer",
                        transition: "background 120ms, border-color 120ms",
                      }}
                    >
                      <input {...getLicenseInputProps()} />
                      <Upload size={16} style={{ opacity: 0.7 }} />
                      {licenseText.trim() ? (
                        <span style={{ color: "var(--ink)" }}>
                          License loaded · drop another to replace
                        </span>
                      ) : isLicenseDragActive ? (
                        <span>Drop the .lic file</span>
                      ) : (
                        <span>Drop .lic file here · or click to browse</span>
                      )}
                    </div>
                  </div>
                  <div>
                    <div className="eyebrow" style={{ marginBottom: 6 }}>
                      Or paste contents
                    </div>
                    <textarea
                      value={licenseText}
                      onChange={(e) => setLicenseText(e.target.value)}
                      placeholder={"-----BEGIN SPECTRA LICENSE-----\n…\n-----END SPECTRA LICENSE-----"}
                      spellCheck={false}
                      style={{
                        width: "100%",
                        minHeight: 130,
                        fontFamily: "var(--font-mono)",
                        fontSize: "var(--fs-xs)",
                        padding: 10,
                        color: "var(--ink)",
                        background: "var(--bg-sunken)",
                        border: "1px solid var(--line)",
                        borderRadius: "var(--radius-md)",
                        resize: "vertical",
                      }}
                    />
                  </div>
                </div>
              }
              primary={
                <button
                  className="btn accent"
                  type="button"
                  disabled={busy || !licenseText.trim()}
                  onClick={handleInstall}
                >
                  {busy ? "Verifying…" : "Activate license"} <Upload size={14} />
                </button>
              }
              secondary={
                <button
                  className="btn ghost"
                  type="button"
                  disabled={busy}
                  onClick={() => setStep("info")}
                >
                  <ChevronLeft size={14} /> Back
                </button>
              }
            />
          )}
        </div>
      </div>

      {/* Footer — monospace legend, per brand */}
      <div
        style={{
          position: "absolute",
          bottom: 18,
          left: 32,
          right: 32,
          display: "flex",
          justifyContent: "space-between",
          fontFamily: "var(--font-mono)",
          fontSize: "var(--fs-xxs)",
          color: "var(--ink-dim)",
          letterSpacing: "0.12em",
          textTransform: "uppercase",
          zIndex: 1,
        }}
      >
        <span>Local-first · No telemetry</span>
        <span>Spectra · v2.0.0</span>
      </div>
    </div>
  );
}

function Section({
  eyebrow,
  title,
  body,
  primary,
  secondary,
}: {
  eyebrow: string;
  title: string;
  body: ReactNode;
  primary: ReactNode;
  secondary: ReactNode;
}) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h2
          style={{
            fontFamily: "var(--font-sans)",
            fontWeight: 500,
            fontSize: "var(--fs-lg)",
            margin: "6px 0 0",
            letterSpacing: "-0.01em",
            color: "var(--ink)",
          }}
        >
          {title}
        </h2>
      </div>
      <div>{body}</div>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 10,
          marginTop: 6,
          paddingTop: 14,
          borderTop: "1px solid var(--line)",
        }}
      >
        <div>{secondary}</div>
        <div>{primary}</div>
      </div>
    </div>
  );
}

function Field({
  label,
  value,
  onChange,
  required,
  placeholder,
  type = "text",
  autoFocus,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  required?: boolean;
  placeholder?: string;
  type?: string;
  autoFocus?: boolean;
}) {
  return (
    <label style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      <span className="eyebrow">
        {label}
        {required ? " · required" : ""}
      </span>
      <input
        type={type}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        autoFocus={autoFocus}
        style={{
          width: "100%",
          height: 36,
          padding: "0 12px",
          fontFamily: "var(--font-sans)",
          fontSize: "var(--fs-base)",
          color: "var(--ink)",
          background: "var(--bg-elev)",
          border: "1px solid var(--line-strong)",
          borderRadius: "var(--radius-sm)",
          outline: "none",
        }}
      />
    </label>
  );
}

function FingerprintTag({ fingerprint }: { fingerprint: string }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
      <span className="eyebrow">Machine ID</span>
      <span
        className="mono"
        style={{
          fontSize: "var(--fs-sm)",
          color: "var(--ink-2)",
          letterSpacing: "0.02em",
        }}
      >
        {fingerprint.slice(0, 16)}…{fingerprint.slice(-4)}
      </span>
    </div>
  );
}

function TimelineHint({ step }: { step: Step }) {
  const steps: { key: Step; label: string }[] = [
    { key: "info", label: "Overview" },
    { key: "form", label: "Details" },
    { key: "sent", label: "Email" },
    { key: "upload", label: "Install" },
  ];
  const activeIdx = steps.findIndex((s) => s.key === step);
  return (
    <div
      style={{
        display: "flex",
        gap: 18,
        fontFamily: "var(--font-mono)",
        fontSize: "var(--fs-xxs)",
        letterSpacing: "0.12em",
        textTransform: "uppercase",
      }}
    >
      {steps.map((s, i) => (
        <span
          key={s.key}
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 6,
            color: i === activeIdx ? "var(--ink)" : "var(--ink-dim)",
          }}
        >
          <span
            style={{
              width: 6,
              height: 6,
              borderRadius: "50%",
              background: i === activeIdx ? "var(--accent)" : "var(--line-strong)",
            }}
          />
          {s.label}
        </span>
      ))}
    </div>
  );
}
