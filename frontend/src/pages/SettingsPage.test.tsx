// @vitest-environment jsdom
/** What the settings page says about the program itself. */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
});
vi.mock("@/api/settings", () => ({ getCurrentSettings: async () => ({}), getPresets: async () => ({ presets: {} }) }));
vi.mock("@/components/licensing/LicensePanel", () => ({ LicensePanel: () => null }));
const { exit, shutdownApp } = vi.hoisted(() => ({ exit: vi.fn(async () => undefined), shutdownApp: vi.fn(async () => ({})) }));
vi.mock("@tauri-apps/plugin-process", () => ({ exit }));
vi.mock("@/api/system", () => ({ shutdownApp }));

import { SettingsPage } from "./SettingsPage";
import { version } from "../../package.json";

const show = () => render(<QueryClientProvider client={new QueryClient()}><SettingsPage /></QueryClientProvider>);

afterEach(() => {
  cleanup();
  Reflect.deleteProperty(window, "__TAURI_INTERNALS__");
  vi.clearAllMocks();
});

it("says its version, and shows the licences of its components", async () => {
  vi.stubGlobal("fetch", vi.fn(async (address: string) => ({ ok: true, text: async () => `text of ${address}` })));
  show();
  expect(screen.getByText(`Nitida v${version}`, { exact: false })).toBeTruthy();
  expect(fetch).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Licences of the components" }));
  expect(await screen.findByText("text of /licences.txt")).toBeTruthy();
});

it("quits the whole program, not only its engine", async () => {
  // On a Mac, window.close() does nothing in a window that the page has not opened itself.
  vi.stubGlobal("__TAURI_INTERNALS__", {});
  show();
  fireEvent.click(screen.getByRole("button", { name: "Quit Nitida" }));
  await waitFor(() => expect(exit).toHaveBeenCalledWith(0));
  expect(shutdownApp).not.toHaveBeenCalled(); // the shell stops the engine, as when the window is closed
});

it("stops the engine from a page in a browser", async () => {
  const close = vi.spyOn(window, "close").mockImplementation(() => undefined);
  show();
  fireEvent.click(screen.getByRole("button", { name: "Quit Nitida" }));
  await waitFor(() => expect(close).toHaveBeenCalled());
  expect(shutdownApp).toHaveBeenCalledTimes(1);
  expect(exit).not.toHaveBeenCalled();
  close.mockRestore();
});
