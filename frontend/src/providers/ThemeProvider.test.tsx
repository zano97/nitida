// @vitest-environment jsdom
import { act, cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ThemeProvider, useTheme } from "./ThemeProvider";

/** What the computer shows, and who wants to know when it changes. */
let dark = false;
let listeners = new Set<() => void>();
const goes = (now: boolean) => act(() => { dark = now; listeners.forEach((tell) => tell()); });
const page = () => [document.documentElement.className, document.documentElement.getAttribute("data-theme")];
let choose: ReturnType<typeof useTheme>["setTheme"];
const Buttons = () => { choose = useTheme().setTheme; return null; };

beforeEach(() => {
  dark = false; listeners = new Set();
  const kept = new Map<string, string>();
  vi.stubGlobal("localStorage", { getItem: (key: string) => kept.get(key) ?? null, setItem: (key: string, value: string) => kept.set(key, value) });
  vi.stubGlobal("matchMedia", () => ({
    get matches() { return dark; },
    addEventListener: (_: string, tell: () => void) => listeners.add(tell),
    removeEventListener: (_: string, tell: () => void) => listeners.delete(tell),
  }));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("goes dark with the computer in the evening, while the program is open", () => {
  render(<ThemeProvider><Buttons /></ThemeProvider>);
  expect(page()).toEqual(["light", "light"]);
  goes(true); expect(page()).toEqual(["dark", "dark"]);
  goes(false); expect(page()).toEqual(["light", "light"]);
});

it("keeps the theme the user has chosen, whatever the computer does", () => {
  const { unmount } = render(<ThemeProvider><Buttons /></ThemeProvider>);
  act(() => choose("light"));
  goes(true); expect(page()).toEqual(["light", "light"]);
  act(() => choose("system")); expect(page()).toEqual(["dark", "dark"]);
  unmount(); expect(listeners.size).toBe(0);
});
