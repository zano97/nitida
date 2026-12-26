// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const { relaunch, updater } = vi.hoisted(() => ({ relaunch: vi.fn(async () => undefined), updater: { current: {} } }));
vi.mock("@tauri-apps/plugin-process", () => ({ relaunch }));
vi.mock("@/hooks/useUpdater", () => ({ useUpdater: () => updater.current }));

import { UpdateBanner } from "./UpdateBanner";

const download = vi.fn(async () => undefined);
const install = vi.fn(async () => undefined);
const show = (state: object) => {
  updater.current = { version: "2.3.0", progress: 0, downloaded: false, error: null, download, install, ...state };
  return render(<UpdateBanner />);
};
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }));

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("the banner of an update", () => {
  it("is not there without one", () => {
    expect(show({ status: "idle" }).container.innerHTML).toBe("");
  });

  it("downloads first and installs only on a second click", () => {
    show({ status: "available" });
    press("Download update");
    expect(download).toHaveBeenCalledTimes(1);
    expect(install).not.toHaveBeenCalled();
    cleanup();
    show({ status: "ready", downloaded: true });
    press("Install and restart");
    expect(install).toHaveBeenCalledTimes(1);
  });

  it("says why a download has failed and tries it again", () => {
    show({ status: "error", error: "connection reset" });
    expect(screen.getByRole("alert").textContent).toContain("The download failedconnection reset");
    press("Try again");
    expect(download).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("button", { name: "Restart Nitida" })).toBeNull();
  });

  it("after an installation that failed, installs again or starts the engine again", () => {
    show({ status: "error", error: "Permission denied (os error 13)", downloaded: true });
    expect(screen.getByRole("alert").textContent).toMatch(/could not be installed.*Permission denied/);
    press("Try again");
    expect(install).toHaveBeenCalledTimes(1);
    expect(download).not.toHaveBeenCalled();
    press("Restart Nitida");
    expect(relaunch).toHaveBeenCalledTimes(1);
  });
});
