// @vitest-environment jsdom
import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, renderHook, waitFor } from "@testing-library/react";

// Every side effect the install flow triggers, in the order it happened. The
// ORDER is the point: the Python sidecar has to be gone before the installer
// starts overwriting the files it has memory-mapped.
const calls: string[] = [];

/** A promise that never settles — what a wedged backend actually gives us. */
const never = <T>(): Promise<T> => new Promise<T>(() => {});

let shutdownImpl: () => Promise<{ shutting_down: boolean }> = async () => {
  calls.push("shutdown");
  return { shutting_down: true };
};
let invokeImpl: (cmd: string) => Promise<unknown> = async (cmd: string) => {
  calls.push(cmd);
};
let healthImpl: () => Promise<unknown> = async () => {
  calls.push("health");
  throw new Error("connection refused");
};

const install = vi.fn(async () => {
  calls.push("install");
});
const download = vi.fn(async (cb?: (e: any) => void) => {
  cb?.({ event: "Started", data: { contentLength: 4 } });
  cb?.({ event: "Finished" });
});

vi.mock("@tauri-apps/plugin-updater", () => ({
  check: async () => ({ version: "2.1.5", download, install }),
}));
vi.mock("@tauri-apps/plugin-process", () => ({
  relaunch: async () => {
    calls.push("relaunch");
  },
}));
vi.mock("@tauri-apps/api/core", () => ({
  invoke: (cmd: string) => invokeImpl(cmd),
}));
vi.mock("@/api/system", () => ({
  shutdownApp: () => shutdownImpl(),
  getHealth: () => healthImpl(),
}));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

/** Load the hook with the Tauri runtime present (IS_TAURI is module-level). */
async function loadHook() {
  (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = {};
  vi.resetModules();
  return (await import("./useUpdater")).useUpdater;
}

async function runInstall() {
  const useUpdater = await loadHook();
  const { result } = renderHook(() => useUpdater());
  await waitFor(() => expect(result.current.status).toBe("available"));
  await act(async () => {
    await result.current.install();
  });
}

describe("useUpdater install", () => {
  beforeEach(() => {
    calls.length = 0;
    shutdownImpl = async () => {
      calls.push("shutdown");
      return { shutting_down: true };
    };
    invokeImpl = async (cmd: string) => {
      calls.push(cmd);
    };
    // A backend that has stopped answering: the poll bails out on the first try.
    healthImpl = async () => {
      calls.push("health");
      throw new Error("connection refused");
    };
  });
  afterEach(() => {
    cleanup();
    delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
  });

  it("tears the backend down before installing, then relaunches", async () => {
    await runInstall();
    expect(calls).toEqual([
      "shutdown",
      "health",
      "prepare_shutdown",
      "install",
      "relaunch",
    ]);
  });

  it("still installs when the graceful shutdown fails", async () => {
    shutdownImpl = async () => {
      calls.push("shutdown");
      throw new Error("backend already gone");
    };
    await runInstall();
    // No health poll: the graceful attempt threw. The force path still runs.
    expect(calls).toEqual(["shutdown", "prepare_shutdown", "install", "relaunch"]);
  });

  it("still installs when prepare_shutdown is unavailable", async () => {
    invokeImpl = async (cmd: string) => {
      calls.push(cmd);
      throw new Error("command not found");
    };
    await runInstall();
    // A missing/failing command must not cost the user their update.
    expect(calls).toEqual([
      "shutdown",
      "health",
      "prepare_shutdown",
      "install",
      "relaunch",
    ]);
  });

  // The three below are the wedged-backend cases, and they are NOT the same as
  // the failing ones above: a request that hangs never rejects, so the
  // try/catch around it never fires. apiClient waits 30 minutes before giving
  // up, which without our own deadline means install() is never reached and the
  // UI sits in "installing" forever.
  it("installs when POST /api/shutdown never answers", async () => {
    shutdownImpl = () => {
      calls.push("shutdown");
      return never();
    };
    await runInstall();
    // No health poll: the timed-out request took the same branch as a failure.
    expect(calls).toEqual(["shutdown", "prepare_shutdown", "install", "relaunch"]);
  }, 20_000);

  it("installs when GET /api/health never answers", async () => {
    healthImpl = () => {
      calls.push("health");
      return never();
    };
    await runInstall();
    // One probe, timed out, treated as "gone" — the force path handles a
    // backend that is alive but too wedged to answer.
    expect(calls).toEqual(["shutdown", "health", "prepare_shutdown", "install", "relaunch"]);
  }, 20_000);

  it("installs when nothing in the teardown ever answers", async () => {
    shutdownImpl = () => {
      calls.push("shutdown");
      return never();
    };
    invokeImpl = (cmd: string) => {
      calls.push(cmd);
      return never();
    };
    await runInstall();
    expect(calls).toEqual(["shutdown", "prepare_shutdown", "install", "relaunch"]);
  }, 20_000);
});
