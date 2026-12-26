import { MutationObserver, onlineManager, QueryObserver } from "@tanstack/react-query";
import { expect, it, vi } from "vitest";
import { apiClient } from "@/api/client";
import { queryClient } from "./queryClient";

it("asks once more when the engine did not answer, not when it refused", async () => {
  const lost = vi.fn(async () => { throw new Error("Network Error"); });
  const refused = vi.fn(async () => { throw Object.assign(new Error("400"), { response: { status: 400 } }); });
  await queryClient.prefetchQuery({ queryKey: ["lost"], queryFn: lost, retryDelay: 0 });
  await queryClient.prefetchQuery({ queryKey: ["refused"], queryFn: refused, retryDelay: 0 });
  expect([lost.mock.calls.length, refused.mock.calls.length]).toEqual([2, 1]);
});

it("does not wait for a network: the engine is on this computer", async () => {
  onlineManager.setOnline(false);
  try {
    const engine = vi.fn(async () => "fitted");
    expect(await queryClient.fetchQuery({ queryKey: ["offline"], queryFn: engine })).toBe("fitted");
    expect(await new MutationObserver(queryClient, { mutationFn: engine }).mutate()).toBe("fitted");
  } finally {
    onlineManager.setOnline(true);
  }
}, 3_000);

it("asks again what is on screen when the engine is back", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  let running = false;
  const asked: string[] = [];
  apiClient.defaults.adapter = async (config) => {
    asked.push(config.url!);
    const response = { data: config.url, status: config.url === "/refused" ? 400 : 200, statusText: "", headers: {}, config };
    if (!running) throw Object.assign(new Error("Network Error"), { code: "ERR_NETWORK", config });
    if (response.status === 400) throw Object.assign(new Error("400"), { response, config });
    return response;
  };
  const get = (url: string) => async () => (await apiClient.get(url)).data;
  const shown = (url: string) => {
    const observer = new QueryObserver(queryClient, { queryKey: [url], queryFn: get(url), retry: false });
    observer.subscribe(() => undefined);
    return observer;
  };
  const [steps, left] = [shown("/steps"), shown("/left")];
  await vi.waitFor(() => expect([steps.getCurrentResult().isError, left.getCurrentResult().isError]).toEqual([true, true]));
  left.destroy();                         // its page was closed: it is asked when it opens again

  running = true;
  asked.length = 0;
  await get("/answer")();
  await vi.waitFor(() => expect(steps.getCurrentResult().data).toBe("/steps"));
  expect(asked).toEqual(["/answer", "/steps"]);

  // Afterwards nothing is asked twice, nor what the engine has refused.
  const refused = shown("/refused");
  await vi.waitFor(() => expect(refused.getCurrentResult().isError).toBe(true));
  await get("/answer")();
  expect(asked).toEqual(["/answer", "/steps", "/refused", "/answer"]);
  steps.destroy();
  refused.destroy();
});
