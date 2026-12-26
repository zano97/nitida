// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const { invoke, relaunch } = vi.hoisted(() => ({ invoke: vi.fn(), relaunch: vi.fn(async () => undefined) }));
vi.mock("@tauri-apps/api/core", () => ({ invoke }));
vi.mock("@tauri-apps/plugin-process", () => ({ relaunch }));

import { EngineGate } from "./EngineGate";

const started = vi.fn();
function App() {
  started();
  return <p>The app</p>;
}
const show = (desktop: boolean) => {
  if (desktop) vi.stubGlobal("__TAURI_INTERNALS__", {});
  render(<EngineGate><App /></EngineGate>);
};

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

describe("the app before its engine", () => {
  it("shows why the engine did not start, and nothing of the app sends a request", async () => {
    invoke.mockResolvedValue("Nitida is already running on this computer.");
    show(true);
    expect((await screen.findByRole("alert")).textContent).toBe("Nitida is already running on this computer.");
    expect(invoke).toHaveBeenCalledWith("backend_status");
    expect(started).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("Try again"));
    expect(relaunch).toHaveBeenCalled();
  });

  it("opens the app when the engine was started, and when the shell does not answer", async () => {
    for (const answer of [async () => null, async () => { throw new Error("no such command"); }]) {
      invoke.mockImplementation(answer);
      show(true);
      expect(started).not.toHaveBeenCalled();
      expect(await screen.findByText("The app")).toBeTruthy();
      cleanup();
      vi.clearAllMocks();
    }
  });

  it("asks nobody in a browser", () => {
    show(false);
    expect(screen.getByText("The app")).toBeTruthy();
    expect(invoke).not.toHaveBeenCalled();
  });
});
