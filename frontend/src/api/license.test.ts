/** Who is asked for a license key: the installers, not a copy started from the source code. */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const store = vi.hoisted(() => ({
  readRecord: vi.fn(async () => null), writeRecord: vi.fn(), clearRecord: vi.fn(), openExternal: vi.fn(),
}));
vi.mock("@/lib/licenseStore", () => store);

const ORGANIZATION = "VITE_POLAR_ORGANIZATION_ID";
/** The module reads its settings once, when it is loaded. */
const load = (organization: string) => {
  vi.stubEnv(ORGANIZATION, organization);
  vi.resetModules();
  return import("./license");
};
const settings = (file: string) => readFileSync(fileURLToPath(new URL(`../../${file}`, import.meta.url)), "utf8");

beforeEach(() => vi.stubGlobal("fetch", vi.fn(async () => { throw new Error("no network in this test"); })));
afterEach(() => { vi.unstubAllEnvs(); vi.unstubAllGlobals(); vi.clearAllMocks(); });

it("opens without a key, and asks nobody, where Polar is not set up", async () => {
  const license = await load("");
  for (const status of [await license.getLicenseStatus(), await license.activateAndStore("NITIDA-ANY-KEY")]) {
    expect(status.state).toBe("NOT_NEEDED");
    expect(license.isAllowed(status.state)).toBe(true);
  }
  expect(fetch).not.toHaveBeenCalled();
  expect(store.readRecord).not.toHaveBeenCalled();
  expect(store.writeRecord).not.toHaveBeenCalled();
});

it("stays closed without a key where Polar is set up", async () => {
  const license = await load("an-organization");
  const status = await license.getLicenseStatus();
  expect(status.state).toBe("UNLICENSED");
  expect(license.isAllowed(status.state)).toBe(false);
});

it.each([[429, "NEEDS_RECONNECT"], [500, "NEEDS_RECONNECT"], [503, "NEEDS_RECONNECT"], [404, "INVALID"], [422, "INVALID"]])(
  "calls a key wrong only when Polar says so (answer %i)", async (answer, state) => {
    const license = await load("an-organization");
    vi.mocked(fetch).mockResolvedValue(new Response("{}", { status: answer }));
    expect((await license.activateAndStore("NITIDA-A-RIGHT-KEY")).state).toBe(state);
    expect(store.writeRecord).not.toHaveBeenCalled();
  });

it("is set up in the installers, and not in a copy that run.sh starts", () => {
  // Without this line a release would open for everybody. release.yml builds the page and looks for it there too.
  expect(settings(".env.production")).toMatch(new RegExp(`^${ORGANIZATION}=[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$`, "m"));
  expect(settings(".env.development")).not.toContain(ORGANIZATION);
});
