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
const check = vi.fn(async () => ({ version: "2.1.5", download, install }));

vi.mock("@tauri-apps/plugin-updater", () => ({ check: () => check() }));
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
    vi.clearAllMocks();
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

  it("covers the page meanwhile, and after a failure installs again without a second download", async () => {
    const useUpdater = await loadHook();
    const { useUiStore } = await import("@/store/uiStore");
    const { result } = renderHook(() => useUpdater());
    await waitFor(() => expect(result.current.status).toBe("available"));
    install.mockImplementationOnce(async () => {
      expect(useUiStore.getState().loadingOverlayVisible).toBe(true);
      throw new Error("Permission denied (os error 13)");
    });
    await act(() => result.current.install());
    expect(result.current).toMatchObject({
      status: "error", downloaded: true, error: "Permission denied (os error 13)",
    });
    expect(useUiStore.getState().loadingOverlayVisible).toBe(false);
    calls.length = 0;
    await act(() => result.current.install());
    expect(calls).toEqual(["shutdown", "health", "prepare_shutdown", "install", "relaunch"]);
    expect(download).toHaveBeenCalledTimes(1);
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

/** The sidebar is mounted anew for every analysis: also when the next file is loaded. */
describe("the download, while one goes on working", () => {
  beforeEach(() => vi.clearAllMocks());
  afterEach(() => {
    cleanup();
    delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
  });

  it("goes on in another analysis, and is there when it has ended", async () => {
    const useUpdater = await loadHook();
    let step: (event: unknown) => void;
    let end: () => void;
    download.mockImplementationOnce((onEvent) => {
      step = onEvent!;
      return new Promise<void>((resolve) => { end = resolve; });
    });
    const first = renderHook(() => useUpdater());
    await waitFor(() => expect(first.result.current.status).toBe("available"));
    act(() => {
      void first.result.current.download();
      step({ event: "Started", data: { contentLength: 100 } });
      step({ event: "Progress", data: { chunkLength: 40 } });
    });
    first.unmount();

    const second = renderHook(() => useUpdater());
    expect(second.result.current).toMatchObject({ status: "downloading", progress: 40, version: "2.1.5" });
    await act(() => second.result.current.download());
    act(() => step({ event: "Progress", data: { chunkLength: 15 } }));
    expect(second.result.current.progress).toBe(55);
    second.unmount();
    await act(async () => end());

    const third = renderHook(() => useUpdater());
    expect(third.result.current).toMatchObject({ status: "ready", downloaded: true });
    expect(download).toHaveBeenCalledTimes(1);
    expect(check).toHaveBeenCalledTimes(1);
  });

  it("is looked for again when the first time there was no network", async () => {
    check.mockRejectedValueOnce(new Error("offline"));
    vi.spyOn(console, "warn").mockImplementationOnce(() => undefined);
    const useUpdater = await loadHook();
    const first = renderHook(() => useUpdater());
    await act(async () => undefined);
    expect(first.result.current.status).toBe("idle");
    first.unmount();
    const second = renderHook(() => useUpdater());
    await waitFor(() => expect(second.result.current.status).toBe("available"));
  });

  it("can be tried again when it failed", async () => {
    download.mockRejectedValueOnce(new Error("connection reset"));
    vi.spyOn(console, "error").mockImplementationOnce(() => undefined);
    const useUpdater = await loadHook();
    const { result } = renderHook(() => useUpdater());
    await waitFor(() => expect(result.current.status).toBe("available"));
    await act(() => result.current.download());
    expect(result.current).toMatchObject({ status: "error", error: "connection reset", downloaded: false });
    await act(() => result.current.download());
    expect(result.current).toMatchObject({ status: "ready", error: null });
  });
});
