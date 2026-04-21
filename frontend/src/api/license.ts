import { apiClient, api } from "./client";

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
 * Request an activation-request JSON blob from the backend. Triggers a
 * browser download immediately — the user then emails the file to the vendor.
 */
export async function downloadActivationRequest(input: ActivationRequestInput): Promise<string> {
  const response = await apiClient.post("/license/activation-request", input, {
    responseType: "blob",
  });
  const blob = response.data as Blob;
  const cd = (response.headers["content-disposition"] as string | undefined) ?? "";
  const match = cd.match(/filename="?([^";]+)"?/i);
  const filename = match?.[1] ?? "spectra_activation_request.json";

  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
  return filename;
}

export function installLicense(licenseText: string): Promise<InstallLicenseResult> {
  return api.post<InstallLicenseResult>("/license/install", { license: licenseText }, { silent: true });
}

/** Wipe the installed license. Used by the Settings deactivate flow. */
export function deactivateLicense(): Promise<{ deleted: boolean }> {
  return api.del<{ deleted: boolean }>("/license/");
}
