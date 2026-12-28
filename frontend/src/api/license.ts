// Polar-backed licensing (Merchant of Record). No license server of our own:
// Polar issues, validates and revokes keys. The desktop app validates the
// customer's key against Polar and gates access client-side.
//
// Anti-tamper (works offline, but can't be cheated forever):
//   • Trust the server clock (HTTP `Date` header), never the local clock, for
//     expiry and for the rollback guard.
//   • Mandatory online re-validation every RECHECK_DAYS, with a limited offline
//     GRACE window after that before the app locks.
//   • If the local clock is behind the last server time we saw, treat it as
//     tampered and force a reconnect.
//
// The key is free, and only the installers ask for it: they are built with the
// Polar settings of .env.production. A copy without those settings, such as the
// one that run.sh starts from the source code, asks for none.
import { readRecord, writeRecord, clearRecord, openExternal } from "@/lib/licenseStore";

const ORG_ID = import.meta.env.VITE_POLAR_ORGANIZATION_ID as string | undefined;
const BENEFIT_ID = import.meta.env.VITE_POLAR_BENEFIT_ID as string | undefined;
const PORTAL_URL = import.meta.env.VITE_POLAR_CUSTOMER_PORTAL_URL as string | undefined;
const RECHECK_DAYS = Number(import.meta.env.VITE_LICENSE_RECHECK_DAYS ?? 7);
const GRACE_DAYS = Number(import.meta.env.VITE_LICENSE_GRACE_DAYS ?? 3);

const POLAR_BASE = "https://api.polar.sh/v1/customer-portal/license-keys";
const DAY = 86_400_000;
const CLOCK_SKEW = 5 * 60_000; // tolerate 5 min of honest clock skew

export type LicenseState =
  | "VALID"
  | "GRACE"
  | "UNLICENSED"
  | "EXPIRED"
  | "REVOKED"
  | "NEEDS_RECONNECT"
  | "DEVICE_LIMIT"
  | "INVALID"
  | "NOT_NEEDED";

export interface LicenseStatus {
  state: LicenseState;
  /** Honest one-line message, shown in mono per the brand voice. */
  message: string;
  expiresAt: string | null;
  customerName: string | null;
  customerEmail: string | null;
  /** Masked key for display, e.g. "••••-A1B2". */
  keyDisplay: string | null;
  offline: boolean;
}

interface LicenseRecord {
  key: string;
  activationId?: string;
  status: string; // granted | revoked | disabled
  expiresAt: string | null;
  customerName: string | null;
  customerEmail: string | null;
  lastServerTime: number; // ms — last server time observed (rollback guard)
  lastValidatedServerTime: number; // ms — server time at last successful validation
}

const ALLOWED: ReadonlySet<LicenseState> = new Set(["VALID", "GRACE", "NOT_NEEDED"]);
/** Whether a given state grants access to the app. */
export function isAllowed(state: LicenseState): boolean {
  return ALLOWED.has(state);
}

const MESSAGES: Record<LicenseState, string> = {
  VALID: "license valid",
  GRACE: "offline — reconnect soon to keep your license active",
  UNLICENSED: "no license key on this device",
  EXPIRED: "license expired",
  REVOKED: "license revoked",
  NEEDS_RECONNECT: "reconnect required — go online to re-validate",
  DEVICE_LIMIT: "device limit reached for this license",
  INVALID: "license key not recognized",
  NOT_NEEDED: "this copy needs no license key",
};

function mask(key: string): string {
  return `••••-${key.trim().slice(-4).toUpperCase()}`;
}

function serverNow(res: Response): number {
  const d = res.headers.get("date");
  const t = d ? Date.parse(d) : NaN;
  return Number.isFinite(t) ? t : Date.now();
}

function bare(state: LicenseState, offline = false): LicenseStatus {
  return {
    state,
    message: MESSAGES[state],
    expiresAt: null,
    customerName: null,
    customerEmail: null,
    keyDisplay: null,
    offline,
  };
}

function fromRecord(rec: LicenseRecord, state: LicenseState, offline: boolean): LicenseStatus {
  return {
    state,
    message: MESSAGES[state],
    expiresAt: rec.expiresAt,
    customerName: rec.customerName,
    customerEmail: rec.customerEmail,
    keyDisplay: mask(rec.key),
    offline,
  };
}

interface PolarResult {
  res: Response;
  body: any;
}

async function polar(path: string, payload: Record<string, unknown>): Promise<PolarResult> {
  const res = await fetch(`${POLAR_BASE}/${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({ organization_id: ORG_ID, ...payload }),
  });
  // Polar is down or has too much to do. That says nothing about the key: it counts as having no connection.
  if (res.status === 429 || res.status >= 500) throw new Error(`Polar answers ${res.status}`);
  const body = await res.json().catch(() => ({}));
  return { res, body };
}

function deviceLabel(): string {
  const p = typeof navigator !== "undefined" ? navigator.platform || "device" : "device";
  return `Nitida · ${p}`;
}

/** Persist a fresh validation result and derive the resulting status. */
async function persist(
  key: string,
  activationId: string | undefined,
  body: any,
  serverTime: number,
): Promise<LicenseStatus> {
  const status: string = body?.status ?? "granted";
  const expiresAt: string | null = body?.expires_at ?? null;
  const rec: LicenseRecord = {
    key,
    activationId,
    status,
    expiresAt,
    customerName: body?.user?.public_name ?? body?.customer?.name ?? null,
    customerEmail: body?.user?.email ?? body?.customer?.email ?? null,
    lastServerTime: serverTime,
    lastValidatedServerTime: serverTime,
  };
  await writeRecord(rec);

  if (status === "revoked" || status === "disabled") return fromRecord(rec, "REVOKED", false);
  if (expiresAt && serverTime > Date.parse(expiresAt)) return fromRecord(rec, "EXPIRED", false);
  return fromRecord(rec, "VALID", false);
}

/**
 * Activate (if the benefit enforces a device limit) and validate a key the
 * user just entered, then persist. Used by the ActivationScreen.
 */
export async function activateAndStore(rawKey: string): Promise<LicenseStatus> {
  if (!ORG_ID) return bare("NOT_NEEDED");
  const key = rawKey.trim();
  if (!key) return bare("UNLICENSED");

  let activationId: string | undefined;
  try {
    if (BENEFIT_ID) {
      const { res, body } = await polar("activate", { key, label: deviceLabel() });
      if (res.status === 403) return bare("DEVICE_LIMIT");
      if (!res.ok) return bare("INVALID");
      activationId = body?.id;
    }
    const { res, body } = await polar("validate", {
      key,
      ...(activationId ? { activation_id: activationId } : {}),
    });
    if (res.status === 404 || res.status === 400 || res.status === 403) return bare("INVALID");
    if (!res.ok) return bare("INVALID");
    return await persist(key, activationId, body, serverNow(res));
  } catch {
    // Activation needs connectivity.
    return { ...bare("NEEDS_RECONNECT"), message: "the key could not be checked — check your connection, or try again in a few minutes" };
  }
}

/**
 * Evaluate the gate on launch / interval. Reads the cached record, performs a
 * mandatory online recheck when due, and applies the offline grace + clock
 * rollback rules.
 */
export async function getLicenseStatus(): Promise<LicenseStatus> {
  if (!ORG_ID) return bare("NOT_NEEDED");
  const rec = await readRecord<LicenseRecord>();
  if (!rec?.key) return bare("UNLICENSED");

  const localNow = Date.now();
  const rollback = localNow + CLOCK_SKEW < rec.lastServerTime; // clock moved backwards
  const recheckMs = RECHECK_DAYS * DAY;
  const graceMs = GRACE_DAYS * DAY;
  const elapsed = localNow - rec.lastValidatedServerTime;
  const recheckDue = rollback || elapsed >= recheckMs;

  if (recheckDue) {
    try {
      const { res, body } = await polar("validate", {
        key: rec.key,
        ...(rec.activationId ? { activation_id: rec.activationId } : {}),
      });
      if (res.status === 404 || res.status === 400 || res.status === 403) {
        await clearRecord();
        return bare("INVALID");
      }
      if (res.ok) return await persist(rec.key, rec.activationId, body, serverNow(res));
      // Any other refusal — fall through to offline handling.
    } catch {
      // Network or Polar down — fall through to offline handling.
    }
    // Offline while a recheck is due.
    if (rollback) return fromRecord(rec, "NEEDS_RECONNECT", true);
    if (elapsed < recheckMs + graceMs) return fromRecord(rec, "GRACE", true);
    return fromRecord(rec, "NEEDS_RECONNECT", true);
  }

  // Within the recheck window — trust the cached verdict (offline-friendly),
  // but never grant on a previously-failed verdict, and check expiry against
  // the last trusted server time (never the local clock).
  if (rec.status === "revoked" || rec.status === "disabled") return fromRecord(rec, "REVOKED", true);
  if (rec.expiresAt && rec.lastServerTime > Date.parse(rec.expiresAt)) {
    return fromRecord(rec, "EXPIRED", true);
  }
  return fromRecord(rec, "VALID", true);
}

/** Stored record for the Settings panel (null if none). */
export async function getStoredLicense(): Promise<LicenseRecord | null> {
  return readRecord<LicenseRecord>();
}

/** Remove the license from this device (Settings → deactivate). */
export async function clearLicense(): Promise<void> {
  await clearRecord();
}

export function customerPortalUrl(): string | null {
  return PORTAL_URL ?? null;
}

/** Where a free key is given out. The page, not the checkout itself: an installed program keeps its address. */
export const FREE_LICENSE_URL = "https://nitida-raman.com/#download";

/** Open the page of the website that gives out the free key. */
export async function openFreeLicense(): Promise<void> {
  await openExternal(FREE_LICENSE_URL);
}

/** Open the Polar-hosted customer portal ("My license"). */
export async function openCustomerPortal(): Promise<void> {
  if (PORTAL_URL) await openExternal(PORTAL_URL);
}
