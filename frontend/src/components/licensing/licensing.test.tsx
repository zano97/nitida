// @vitest-environment jsdom
/** The activation page says that a key is free and where to get it; the panel of a copy without a key check has no key to show. */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const { openExternal, readRecord, writeRecord, clearRecord } = vi.hoisted(() => ({
  openExternal: vi.fn(async () => undefined), readRecord: vi.fn(async () => null), writeRecord: vi.fn(), clearRecord: vi.fn(),
}));
vi.mock("@/lib/licenseStore", () => ({ openExternal, readRecord, writeRecord, clearRecord }));

import type { LicenseState, LicenseStatus } from "@/api/license";
import { ActivationScreen } from "./ActivationScreen";
import { LicenseGate } from "./LicenseGate";
import { LicensePanel } from "./LicensePanel";

const status = (state: LicenseState): LicenseStatus => ({
  state, message: `message of ${state}`, expiresAt: null, customerName: null, customerEmail: null, keyDisplay: null, offline: false,
});
const show = (state: LicenseState) => render(<ActivationScreen status={status(state)} onActivated={() => undefined} />);
const freeKey = () => screen.queryByRole("button", { name: "Get your free license" });

afterEach(() => { cleanup(); vi.clearAllMocks(); });

describe("the activation page", () => {
  it("leads who has no key to the page that gives a free one", () => {
    show("UNLICENSED");
    expect(screen.getByText(/No key yet\? It is free/)).toBeTruthy();
    fireEvent.click(freeKey()!);
    expect(openExternal).toHaveBeenCalledWith("https://nitida-raman.com/#download");
  });

  it.each(["EXPIRED", "REVOKED", "INVALID"] as const)("offers a new key when the old one is %s", (state) => {
    show(state);
    expect(freeKey()).toBeTruthy();
  });

  it.each(["NEEDS_RECONNECT", "DEVICE_LIMIT"] as const)("does not send away for a new key when the state is %s", (state) => {
    show(state);
    expect(freeKey()).toBeNull();
  });
});

describe("a saved key that has to be checked again", () => {
  const answers = (...given: Array<Error | Response>) =>
    vi.stubGlobal("fetch", vi.fn(async () => { const next = given.shift(); if (next instanceof Response) return next; throw next; }));
  const open = async () => {
    vi.stubEnv("VITE_POLAR_ORGANIZATION_ID", "an-organization");
    vi.resetModules();                       // the settings are read when the module is loaded
    const { LicenseGate: Gate } = await import("./LicenseGate");
    const old = Date.now() - 20 * 86_400_000;
    readRecord.mockResolvedValue({ key: "NITIDA-SAVED", status: "granted", expiresAt: null, lastServerTime: old, lastValidatedServerTime: old } as never);
    render(<Gate><p>the program</p></Gate>);
    return screen.findByRole("button", { name: "Try again with the saved key" });
  };
  afterEach(() => { vi.unstubAllEnvs(); vi.unstubAllGlobals(); readRecord.mockResolvedValue(null); });

  it("opens the program when the connection is back, without typing the key again", async () => {
    answers(new Error("offline"), new Response('{"status": "granted"}'));
    fireEvent.click(await open());
    expect(await screen.findByText("the program")).toBeTruthy();
  });

  it("says so when the key is no longer known", async () => {
    answers(new Error("offline"), new Response("{}", { status: 404 }));
    fireEvent.click(await open());
    expect(await screen.findByText(/wasn't recognized/)).toBeTruthy();
    expect(freeKey()).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Try again with the saved key" })).toBeNull();
  });
});

describe("a copy from the source code", () => {
  it("opens at once, without the activation page", async () => {
    render(<LicenseGate><p>the program</p></LicenseGate>);
    expect(await screen.findByText("the program")).toBeTruthy();
    expect(screen.queryByLabelText("License key")).toBeNull();
  });

  it("shows no key, no portal and nothing to remove in Settings", async () => {
    render(<QueryClientProvider client={new QueryClient()}><LicensePanel /></QueryClientProvider>);
    await waitFor(() => expect(screen.getByText("Not needed")).toBeTruthy());
    expect(screen.getByText(/needs no license key/)).toBeTruthy();
    expect(screen.queryAllByRole("button")).toEqual([]);
  });
});
