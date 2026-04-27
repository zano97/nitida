import { api } from "./client";

export type LicenseState =
  | "VALID"
  | "UNLICENSED"
  | "EXPIRED"
  | "NOT_YET_VALID"
  | "WRONG_MACHINE"
  | "INVALID_SIGNATURE"
  | "WRONG_PRODUCT"
  | "MALFORMED";

export interface LicenseStatus {
  state: LicenseState;
  message: string;
  expires_at: string | null;
  customer_name: string | null;
  customer_email: string | null;
  license_id: string | null;
  fingerprint: string;
}

export interface ActivationRequestInput {
  name: string;
  email: string;
  organization?: string;
}

export interface ActivationRequestResult {
  /** Absolute path where the backend saved the JSON file. */
  path: string;
  /** Filename only, e.g. "spectra_activation_request_20260424-143052.json". */
  filename: string;
}

export interface InstallLicenseResult {
  success: boolean;
  state: LicenseState;
  message: string;
  expires_at: string | null;
}

/** Polls current license status. Silent — the caller renders the UI. */
export function getLicenseStatus(): Promise<LicenseStatus> {
  return api.get<LicenseStatus>("/license/status", undefined, { silent: true });
}

/**
 * Ask the backend to generate + save the activation-request JSON to the
 * user's Downloads folder. Returns the absolute path so the UI can show
 * it to the user (who then attaches it to their email to the vendor).
 *
 * We used to trigger a browser-style blob download client-side, but that
 * pattern silently fails inside pywebview/WebView2 on Windows (the
 * `<a download>` click after an async fetch is dropped for lack of a
 * "trusted user gesture"). Writing the file server-side is simpler,
 * works uniformly across all platforms, and gives the user a concrete
 * path to point at.
 */
export function downloadActivationRequest(
  input: ActivationRequestInput,
): Promise<ActivationRequestResult> {
  return api.post<ActivationRequestResult>("/license/activation-request", input, {
    silent: true,
  });
}

/** Open the OS file manager at the given path (selecting the file). */
export function revealInFolder(path: string): Promise<{ ok: boolean }> {
  return api.post<{ ok: boolean }>("/license/reveal", { path }, { silent: true });
}

export function installLicense(licenseText: string): Promise<InstallLicenseResult> {
  return api.post<InstallLicenseResult>("/license/install", { license: licenseText }, { silent: true });
}

/** Wipe the installed license. Used by the Settings deactivate flow. */
export function deactivateLicense(): Promise<{ deleted: boolean }> {
  return api.del<{ deleted: boolean }>("/license/");
}
