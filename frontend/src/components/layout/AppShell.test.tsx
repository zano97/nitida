// @vitest-environment jsdom
import { act, cleanup, createEvent, fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { Link, MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("sessionStorage", { getItem: () => "1", setItem: () => undefined });
});
vi.mock("./SplashPage", () => ({ SplashPage: ({ onEnter }: any) => <button onClick={onEnter}>Start</button> }));
vi.mock("@/pages/StartPage", () => ({ StartPage: () => <h1>Start page</h1> }));
const links = () => <><Link to="/">Data</Link><Link to="/fit">Fit</Link><Link to="/broken">Broken</Link></>;
vi.mock("./Header", () => ({ Header: () => null }));
vi.mock("./Sidebar", () => ({ Sidebar: () => links() }));
vi.mock("./StepProgress", () => ({ StepProgress: () => null }));
vi.mock("./MapProgressWidget", () => ({ MapProgressWidget: () => null }));
vi.mock("@/components/common/LoadingOverlay", () => ({ LoadingOverlay: () => null }));

import { useAppStore } from "@/store/appStore";
import { useUiStore } from "@/store/uiStore";
import { AppShell } from "./AppShell";

const scrollTo = vi.fn();

function Page({ name }: { name: string }) {
  const [text, setText] = useState("");
  return <><h1>{name}</h1><input value={text} onChange={(e) => setText(e.target.value)} /></>;
}
function Broken(): never {
  throw new Error("a chart failed");
}

const show = () => render(
  <MemoryRouter>
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<Page name="Data page" />} />
        <Route path="fit" element={<Page name="Fit page" />} />
        <Route path="broken" element={<Broken />} />
      </Route>
    </Routes>
  </MemoryRouter>,
);
const open = (page: string) => fireEvent.click(screen.getByRole("link", { name: page }));

beforeEach(() => {
  cleanup();
  vi.stubGlobal("scrollTo", scrollTo);
  // Recent Chrome versions answer with a promise, and React takes what an effect returns for its clean-up.
  scrollTo.mockReset().mockImplementation(() => Promise.resolve());
  useAppStore.setState({ workspaceId: "a" });
  useUiStore.setState({ start: false });
});

describe("the frame around the pages", () => {
  it("opens every page and every workspace from the top", () => {
    show();
    open("Fit");
    expect(screen.getByRole("heading").textContent).toBe("Fit page");
    // At once: while a page still glides to its top, a click lands beside the button it was meant for.
    const top = { top: 0, left: 0, behavior: "instant" };
    expect(scrollTo.mock.calls).toEqual([[top], [top]]);
    act(() => useAppStore.setState({ workspaceId: "b" }));
    expect(screen.getByRole("heading").textContent).toBe("Fit page");
    expect(scrollTo).toHaveBeenCalledTimes(3);
  });

  it("keeps nothing typed for one workspace in the next", () => {
    show();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "for a" } });
    expect(screen.getByRole("textbox")).toHaveProperty("value", "for a");
    act(() => useAppStore.setState({ workspaceId: "b" }));
    expect(screen.getByRole("textbox")).toHaveProperty("value", "");
  });

  it("shows all workspaces after the title page, and no page can be clicked in the moment it opens", () => {
    vi.useFakeTimers();
    vi.stubGlobal("sessionStorage", { getItem: () => null, setItem: () => undefined });
    show();
    fireEvent.click(screen.getByText("Start"));
    expect(screen.getByRole("heading").textContent).toBe("Start page");
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(screen.queryByTestId("cover")).toBeNull();
    act(() => useUiStore.setState({ start: false }));
    expect(screen.getByRole("heading").textContent).toBe("Data page");
    expect(screen.getByTestId("cover")).toBeTruthy();       // the second click of a double click ends here
    act(() => void vi.advanceTimersByTime(500));
    expect(screen.queryByTestId("cover")).toBeNull();
    vi.useRealTimers();
    vi.stubGlobal("sessionStorage", { getItem: () => "1", setItem: () => undefined });
  });

  it("explains a page that fails, and leaves the others usable", () => {
    const log = vi.spyOn(console, "error").mockImplementation(() => undefined);
    show();
    open("Broken");
    expect(screen.getByRole("heading").textContent).toBe("Something went wrong");
    expect(screen.getByText("a chart failed")).toBeTruthy();
    open("Fit");
    expect(screen.getByRole("heading").textContent).toBe("Fit page");
    log.mockRestore();
  });
});
