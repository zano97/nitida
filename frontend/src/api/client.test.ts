// @vitest-environment jsdom
/** Which session a window works in: adopting, keeping and losing one. */
import type { InternalAxiosRequestConfig } from "axios";
import { beforeEach, describe, expect, it, vi } from "vitest";

const disk = new Map<string, string>();
vi.stubGlobal("localStorage", {
  getItem: (key: string) => disk.get(key) ?? null,
  setItem: (key: string, value: string) => void disk.set(key, value),
  removeItem: (key: string) => void disk.delete(key),
});
const error = vi.hoisted(() => vi.fn());
vi.mock("sonner", () => ({ toast: { error } }));

import {
  api, apiClient, getStoredSessionId, onSessionChange, openSession, SESSION_HEADER, setStoredSessionId,
} from "./client";

const changed = vi.fn();
onSessionChange(changed);

/** The server: `headers` and `status` of its answer, given the session it was asked for. */
function server(answer: (sid: string | null) => { headers?: Record<string, string>; status?: number; detail?: unknown }) {
  apiClient.defaults.adapter = async (config: InternalAxiosRequestConfig) => {
    const { headers = {}, status = 200, detail = "No data loaded" } = answer((config.headers.get(SESSION_HEADER) as string) ?? null);
    const response = { data: { detail }, status, statusText: "", headers, config };
    if (status === 0) throw Object.assign(new Error("Network Error"), { code: "ERR_NETWORK", config });
    if (status < 400) return response;
    throw Object.assign(new Error("failed"), { isAxiosError: true, config, response });
  };
}

describe("the session of a window", () => {
  beforeEach(() => {
    disk.clear();
    changed.mockClear();
    error.mockClear();
    vi.spyOn(console, "error").mockImplementation(() => undefined);
  });

  it("takes the session of the first answer and keeps sending it", async () => {
    const asked: (string | null)[] = [];
    server((sid) => {
      asked.push(sid);
      return { headers: { "x-session-id": sid ?? "one" } };
    });
    await api.get("/status");
    await api.get("/status");
    expect(asked).toEqual([null, "one"]);
    expect(changed.mock.calls).toEqual([["one", false]]);
  });

  it("says once that the session is lost, and moves to one new session only", async () => {
    setStoredSessionId("old");
    let n = 0;
    server((sid) => (sid === "old" ? { headers: { "x-session-id": `new${++n}`, "x-session-lost": "1" } } : {}));
    await Promise.all([api.get("/data/info"), api.get("/fitting/results"), api.get("/map/status")]);
    expect(getStoredSessionId()).toBe("new1");
    expect(changed.mock.calls).toEqual([["new1", true]]);
  });

  it("notices it on a refused request too, without a second message", async () => {
    setStoredSessionId("old");
    server(() => ({ status: 400, headers: { "x-session-id": "new", "x-session-lost": "1" } }));
    await expect(api.post("/fitting/fit")).rejects.toThrow();
    expect(changed.mock.calls).toEqual([["new", true]]);
    expect(error).not.toHaveBeenCalled();
  });

  it("still shows the reason of an ordinary refusal", async () => {
    setStoredSessionId("one");
    server(() => ({ status: 400, headers: { "x-session-id": "one" } }));
    await expect(api.post("/fitting/fit")).rejects.toThrow();
    expect(error).toHaveBeenCalledWith("No data loaded", { id: "No data loaded" });
  });

  it("says which value was refused", async () => {
    server(() => ({ status: 422, detail: [{ loc: ["body", "degree"], msg: "Input should be greater than 0" }] }));
    await expect(api.post("/background/apply")).rejects.toThrow();
    expect(error).toHaveBeenCalledWith("degree: Input should be greater than 0", expect.anything());
  });

  it("says so when an action finds no engine, and keeps quiet about the polling", async () => {
    server(() => ({ status: 0 }));
    await expect(api.get("/status")).rejects.toThrow();
    expect(error).not.toHaveBeenCalled();
    await expect(api.post("/fitting/fit")).rejects.toThrow();
    expect(error).toHaveBeenCalledWith("Nitida's engine is not answering", expect.anything());
  });

  it("does not hear any more what it had asked for the workspace it left", async () => {
    setStoredSessionId("one");
    server((sid) => ({ headers: { "x-session-id": sid! }, status: sid === "one" ? 400 : 200 }));
    const settled = vi.fn();
    void api.post("/fitting/fit").then(settled, settled);
    void api.get("/data/info", undefined, { session: "one" }).then(settled, () => settled("asked by name"));
    openSession("two");
    await expect(api.get("/data/info")).resolves.toBeTruthy();
    await new Promise((r) => setTimeout(r));
    expect(settled.mock.calls).toEqual([["asked by name"]]);
    expect(error).toHaveBeenCalledTimes(1);
    expect(getStoredSessionId()).toBe("two");
  });

  it.each(["/workspaces", "/workspaces/one/ui", "/status", "/settings/presets"])(
    "still hears what it had asked for all of them: %s", async (address) => {
      setStoredSessionId("one");
      server((sid) => ({ headers: { "x-session-id": sid! } }));
      const answer = api.get(address);
      openSession("two");
      await expect(answer).resolves.toBeTruthy();
      expect(getStoredSessionId()).toBe("two");
    },
  );

  it("a request for another session does not move the window there", async () => {
    setStoredSessionId("one");
    server((sid) => ({ headers: { "x-session-id": sid! } }));
    await apiClient.get("/data/info", { headers: { [SESSION_HEADER]: "two" } });
    expect(getStoredSessionId()).toBe("one");
    expect(changed).not.toHaveBeenCalled();
  });
});
