// @vitest-environment jsdom
/** The page of the assistant: a question goes to the server, its answer is shown with its papers. */
import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return {
    getAssistant: vi.fn(), askAssistant: vi.fn(), runAssistant: vi.fn(), deleteAnswer: vi.fn(), deleteAnswers: vi.fn(),
    restoreAnswers: vi.fn(), readArticles: vi.fn(), stopReading: vi.fn(), stopSearches: vi.fn(),
    getDataInfo: vi.fn(), getFitResults: vi.fn(), getMapResults: vi.fn(), calculateCustomParameter: vi.fn(),
    getFitPlot: vi.fn(), getSpectrumPlot: vi.fn(), getHeatmapPlot: vi.fn(), getFigure: vi.fn(),
  };
});
const { toast, saveText, openExternal, navigate, writeText } = vi.hoisted(() => ({
  toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }), saveText: vi.fn(), openExternal: vi.fn(), navigate: vi.fn(), writeText: vi.fn(),
}));
vi.mock("@/api/assistant", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/api/fitting", () => server);
vi.mock("@/api/map", () => server);
vi.mock("@/api/mva", () => server);
vi.mock("@/api/visualization", () => server);
vi.mock("@/lib/saveFile", () => ({ saveText }));
vi.mock("@/lib/licenseStore", () => ({ openExternal }));
vi.mock("sonner", () => ({ toast }));
vi.mock("react-router-dom", async (original) => ({ ...(await original<object>()), useNavigate: () => navigate }));
const { drawn } = vi.hoisted(() => ({ drawn: { figure: undefined as any } }));
vi.mock("@/components/charts/PlotlyChart", () => ({
  PlotlyChart: ({ figure }: { figure: unknown }) => {
    drawn.figure = figure;
    return <div data-testid="chart" />;
  },
}));

import { AssistantPage } from "./AssistantPage";
import type { Answer, Source } from "@/api/assistant";
import { dataInfo, lastFit, renderMap, results } from "@/components/map/testing";
import { makePeak } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import { useUiStore } from "@/store/uiStore";

const lee: Source = {
  authors: "Lee, Changgu; Yan, Hugen", title: "Anomalous Lattice Vibrations of MoS2", journal: "ACS Nano", year: 2010,
  volume: "4", issue: "5", pages: "2695-2700", doi: "10.1021/nn1003937", url: "https://doi.org/10.1021/nn1003937",
  notes: ["Distance of the two modes for one layer"],
};
const answer = (more: Partial<Answer> = {}): Answer => ({
  id: "a1", at: "2026-01-02T10:00:00+00:00", question: "", function: "check_fit", about: {}, others: [],
  text: "**Yes, this fit can be trusted.**", sources: [], figure: null, actions: [], choices: [], current: true,
  unread: [], problem: "", reading: null, ...more,
});
const labels = {
  check_fit: "Can this fit be trusted?", list_values: "Positions, widths, ratios", show_map: "Show a map",
  describe_sample: "What do they say about the sample?", find_papers: "Find papers",
};
/** What the server has: the page asks for it again after each answer. */
let kept: { messages: Answer[]; answering: string | null };
const page = (...messages: Answer[]) => { kept = { messages, answering: null }; };
/** The next answer. It takes the place of the one that it was asked instead of. */
const give = (next: Answer) => server.runAssistant.mockImplementation(async ({ instead_of }: { instead_of?: string }) => {
  page(...kept.messages.filter(({ id }) => id !== instead_of), next);
  return next;
});

const open = () => renderMap(<AssistantPage />);
const card = (name: string) => screen.findByRole("article", { name });
const click = (name: string | RegExp, inside: HTMLElement = document.body) =>
  fireEvent.click(within(inside).getByRole("button", { name }));
/** What the last request to run a function asked for. */
const ran = () => server.runAssistant.mock.lastCall![0];

beforeEach(() => {
  [...Object.values(server), toast, toast.success, toast.error, saveText, openExternal, navigate, writeText].forEach((call) => call.mockReset());
  server.getAssistant.mockImplementation(async () => ({ labels, cards: ["check_fit", "list_values"], materials: ["MoS2", "graphene"], ...kept }));
  server.getDataInfo.mockResolvedValue(dataInfo);
  server.getFitResults.mockResolvedValue(lastFit);
  server.getMapResults.mockResolvedValue(results);
  for (const plot of [server.getFitPlot, server.getSpectrumPlot, server.getHeatmapPlot, server.getFigure]) {
    plot.mockResolvedValue({ data: [], layout: {} });
  }
  saveText.mockResolvedValue("saved");
  server.stopSearches.mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
  useAppStore.setState({
    peaks: [makePeak({ position: 383, width: 6, label: "E2g" }), makePeak({ position: 408, width: 7 })],
    materialName: "MoS2", mapParameter: null, searchPapers: true,
  });
  page();
});
afterEach(cleanup);

describe("asking", () => {
  it("runs the function of a button, with the names on the pages", async () => {
    give(answer({ figure: { kind: "fit" } }));
    open();
    await screen.findByText(/Click one of the questions above/);
    await waitFor(() => expect(server.getMapResults).toHaveBeenCalled());
    fireEvent.click(await screen.findByRole("button", { name: labels.check_fit }));
    const shown = await card(labels.check_fit);
    expect(shown.textContent).toContain("Yes, this fit can be trusted.");
    expect(server.runAssistant.mock.lastCall).toEqual([
      { function: "check_fit" }, { material: "MoS2", papers: true, fit_names: ["E2g", ""], map_names: ["E2g", ""] },
    ]);
    expect(within(shown).getByTestId("chart")).toBeTruthy();
    expect(server.getFitPlot).toHaveBeenCalled();
  });

  it.each([true, false])("gives examples that the data can answer (with a map: %s)", async (withMap) => {
    server.getAssistant.mockImplementation(async () => ({ labels, cards: ["check_fit", ...(withMap ? ["show_map"] : [])], materials: [], ...kept }));
    open();
    await screen.findByText(/Click one of the questions above/);
    expect(!!screen.queryByRole("button", { name: /sulla mappa/ })).toBe(withMap);
    expect(!!screen.queryByRole("button", { name: /monostrato/ })).toBe(!withMap);
  });

  it("sends a question, and empties the field only when there is an answer", async () => {
    server.askAssistant.mockResolvedValueOnce({ message: null, guesses: [] });
    server.askAssistant.mockImplementationOnce(async (question: string) => {
      page(answer({ question }));
      return { message: answer({ question }), guesses: [] };
    });
    open();
    const field = await screen.findByLabelText<HTMLInputElement>("Question");
    fireEvent.change(field, { target: { value: "  asdf " } });
    click("Ask");
    await screen.findByText(/does not understand this question/);
    expect(server.askAssistant.mock.lastCall![0]).toBe("asdf");
    expect(field.value).toBe("  asdf ");
    expect([field.selectionStart, field.selectionEnd]).toEqual([0, 7]);      // typing replaces it
    fireEvent.change(field, { target: { value: "is the fit good?" } });
    fireEvent.submit(field.form!);
    await card("is the fit good?");
    expect(field.value).toBe("");
    expect(screen.queryByText(/does not understand/)).toBeNull();
    expect(screen.getByRole("status").textContent).toBe("Answer: is the fit good?");
  });

  it("does not take away the next question, typed while the first is answered", async () => {
    let arrive = (_: unknown) => undefined as void;
    server.askAssistant.mockReturnValue(new Promise((resolve) => { arrive = resolve; }));
    open();
    const field = await screen.findByLabelText<HTMLInputElement>("Question");
    fireEvent.change(field, { target: { value: "first" } });
    click("Ask");
    await screen.findByRole("region", { name: "Working on it" });
    expect(screen.getByRole("status").textContent).toBe("Working on it");
    fireEvent.change(field, { target: { value: "second" } });
    page(answer({ question: "first" }));
    arrive({ message: answer({ question: "first" }), guesses: [] });
    await card("first");
    expect(field.value).toBe("second");
  });

  it("lets the user choose what an unclear question means", async () => {
    server.askAssistant.mockResolvedValue({ message: null, guesses: ["check_fit", "list_values"] });
    give(answer({ question: "A1g?", function: "list_values", others: ["check_fit"] }));
    open();
    const field = await screen.findByLabelText<HTMLInputElement>("Question");
    fireEvent.change(field, { target: { value: "A1g?" } });
    click("Ask");
    click(labels.list_values, await screen.findByRole("region", { name: "What did you mean?" }));
    await card("A1g?");
    expect(field.value).toBe("");
    expect(ran()).toEqual({ function: "list_values", question: "A1g?", others: ["check_fit"] });
  });

  it("stays usable when a request fails, and keeps the answers there are", async () => {
    page(answer({ question: "earlier", current: false }));
    server.runAssistant.mockRejectedValue(new Error("Papers cannot be searched now."));
    open();
    click("Answer again", await card("earlier"));
    await waitFor(() => expect(server.runAssistant).toHaveBeenCalled());
    await waitFor(() => expect(screen.getByRole("button", { name: labels.check_fit })).toHaveProperty("disabled", false));
    expect(screen.queryByText("Working on it…")).toBeNull();
    await card("earlier");
  });

  it("waits for what was asked before the page was left", async () => {
    kept.answering = "Papers about strain";
    open();
    const working = await screen.findByRole("region", { name: "Working on it" });
    expect(working.textContent).toContain("Papers about strain");
    expect(screen.getByRole("button", { name: labels.check_fit })).toHaveProperty("disabled", true);
    expect(screen.queryByText(/Click one of the questions above/)).toBeNull();
    page(answer({ question: "Papers about strain" }));
    await waitFor(() => card("Papers about strain"));
    expect(screen.queryByText("Working on it…")).toBeNull();
  });

  it("counts a double click once: the second one would hit what has moved there", async () => {
    give(answer());
    open();
    const button = await screen.findByRole("button", { name: labels.check_fit });
    fireEvent.click(button, { detail: 1 });
    fireEvent.click(button, { detail: 2 });
    const cross = within(await card(labels.check_fit)).getByRole("button", { name: "Remove the answer" });
    fireEvent.click(cross, { detail: 2 });
    expect(server.runAssistant).toHaveBeenCalledTimes(1);
    expect(server.deleteAnswer).not.toHaveBeenCalled();
  });

  it("says when the engine does not answer, and tries again", async () => {
    server.getAssistant.mockRejectedValue({ response: { status: 500 } });
    open();
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("engine is not answering");
    server.getAssistant.mockResolvedValue({ labels, cards: [], materials: [], answering: null, messages: [answer()] });
    click("Try again", alert);
    await card(labels.check_fit);
    expect(screen.queryByRole("alert")).toBeNull();
  });
});

describe("an answer", () => {
  it("shows its papers, on the numbers and in a list to copy and to save", async () => {
    page(answer({ text: "One layer, 18.6 cm⁻¹ apart, see www.example.org. [[1]](#ref-1-2)", sources: [{ ...lee, notes: ["Another peak", ...lee.notes] }] }));
    open();
    const shown = await card(labels.check_fit);
    expect(shown.textContent).toContain("apart, see www.example.org. [1]");
    fireEvent.focus(within(shown).getByRole("link", { name: /^Source 1/ }));
    const tooltip = (await screen.findByRole("tooltip")).textContent;
    expect(tooltip).toContain("Distance of the two modes for one layer");       // the note of this place, not of the others
    expect(tooltip).not.toContain("Another peak");
    expect(within(shown).getByRole("group").textContent).toContain("Another peak");
    fireEvent.click(within(shown).getByRole("link", { name: lee.title }));
    expect(openExternal).toHaveBeenCalledWith(lee.url);
    click("Copy", shown);
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(expect.stringMatching(/^\[1\] Lee, C\.; Yan, H\. Anomalous/)));
    click("BibTeX", shown);
    expect(saveText.mock.lastCall![0]).toContain("@article{Lee2010,");
    click("RIS", shown);
    expect(saveText.mock.lastCall![0]).toContain("AU  - Yan, Hugen");
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Sources saved"));
  });

  it("has tables, and names in them as they were written", async () => {
    page(answer({ text: "| Peak | Position |\n| --- | --- |\n| E2g \\| A1g \\~of\\~ www\\.a.it | **383.2** |" }));
    open();
    const rows = within(await card(labels.check_fit)).getAllByRole<HTMLTableRowElement>("row");
    expect(rows.map((row) => [...row.cells].map((cell) => cell.textContent))).toEqual([["Peak", "Position"], ["E2g | A1g ~of~ www.a.it", "383.2"]]);
  });

  it("is copied with its papers, without the marks of the formatting", async () => {
    page(answer({ text: "**A\\_1g** is there. [[1]](#ref-1-1)", sources: [lee] }));
    open();
    click("Copy the answer", await card(labels.check_fit));
    await waitFor(() => expect(writeText).toHaveBeenCalled());
    expect(writeText.mock.lastCall![0]).toMatch(/^Can this fit be trusted\?\n\n\*\*A_1g\*\* is there\. \[1\]\n\n\[1\] Lee, C\./);
    expect(toast.success).toHaveBeenCalledWith("Answer copied");
    writeText.mockRejectedValue(new Error("not allowed"));
    click("Copy", await card(labels.check_fit));
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith("This cannot be copied here", expect.anything()));
  });

  it("gives way to another meaning of the question", async () => {
    page(answer({ id: "old", question: "earlier" }), answer({ question: "E2g ok?", others: ["list_values", "show_map"] }));
    give(answer({ id: "a2", question: "E2g ok?", function: "list_values", text: "Table" }));
    open();
    click(labels.list_values, await card("E2g ok?"));
    await waitFor(async () => expect((await card("E2g ok?")).textContent).toContain("Table"));
    expect(ran()).toEqual({ function: "list_values", question: "E2g ok?", instead_of: "a1", others: ["check_fit", "show_map"] });
    expect(screen.getAllByRole("article")).toHaveLength(2);
    expect(within(await card("earlier")).queryByText("Not what you meant?")).toBeNull();
  });

  it("goes on only from an answer that is still right", async () => {
    const choices = [{ label: "Show D · height", function: "show_map", about: { peaks: [0], quantity: "amp" } }];
    page(answer({ question: "where?", choices, others: ["list_values"], current: false }));
    give(answer({ id: "a2", question: "where?", choices, others: ["list_values"] }));
    open();
    const old = await card("where?");
    within(old).getByRole("button", { name: labels.list_values });      // another meaning of the question is a new answer
    expect(within(old).queryByText("Go on with")).toBeNull();
    click("Answer again", old);
    await screen.findByRole("button", { name: "Show D · height" });
  });

  it("says when the analysis changed after it, and can be made again", async () => {
    page(answer({ current: false, figure: { kind: "fit" }, about: { peaks: [1] }, actions: [{ do: "open", label: "Open the Fit page", page: "/fit" }] }));
    give(answer({ id: "a2" }));
    open();
    const shown = await card(labels.check_fit);
    expect(within(shown).queryByTestId("chart")).toBeNull();
    expect(within(shown).queryByRole("button", { name: "Open the Fit page" })).toBeNull();
    within(shown).getByRole("button", { name: "Answer again" }).focus();
    click("Answer again", shown);
    await waitFor(() => expect(screen.queryByText(/analysis changed after/)).toBeNull());
    expect(ran()).toMatchObject({ function: "check_fit", about: { peaks: [1] }, instead_of: "a1" });
    // The button that had the keyboard is gone.
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("article")));
  });

  it("says so also when the analysis changed while it was written", async () => {
    server.runAssistant.mockImplementation(async () => {
      page(answer({ current: false }));
      return answer();
    });
    open();
    fireEvent.click(await screen.findByRole("button", { name: labels.check_fit }));
    await screen.findByText("The analysis changed after this answer.");
  });

  it("shows older ones when they are asked for", async () => {
    page(...Array.from({ length: 13 }, (_, i) => answer({ id: `a${i}`, question: `question ${i}` })));
    open();
    await card("question 12");
    expect(screen.getAllByRole("article")).toHaveLength(10);
    click("Show earlier answers (3)");
    expect(screen.getAllByRole("article")).toHaveLength(13);
    expect(screen.queryByRole("button", { name: /^Show earlier/ })).toBeNull();
  });

  it("can be removed, alone or with all the others, and brought back", async () => {
    page(answer({ id: "one", question: "one" }), answer({ id: "two", question: "two" }), answer({ id: "three", question: "three" }));
    const all = kept.messages;
    server.deleteAnswer.mockResolvedValue({});
    server.deleteAnswers.mockResolvedValue({});
    server.restoreAnswers.mockResolvedValue({});
    open();
    click("Remove the answer", await card("two"));
    expect(document.activeElement).toBe(await card("one"));
    await waitFor(() => expect(screen.getAllByRole("article").map((one) => one.getAttribute("aria-label"))).toEqual(["three", "one"]));
    expect(server.deleteAnswer.mock.lastCall![0]).toBe("two");
    click("Remove all answers");
    await waitFor(() => expect(screen.queryByRole("article")).toBeNull());
    const [text, { action }] = toast.mock.lastCall!;
    expect([text, action.label]).toEqual(["All answers removed", "Undo"]);
    page(...all);
    action.onClick();
    await waitFor(() => expect(screen.getAllByRole("article")).toHaveLength(3));
    expect(server.restoreAnswers).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["map", { kind: "map", parameter: "peak1_pos", label: "E2g · position (cm⁻¹)", hide_noise: true }, "getHeatmapPlot",
      { parameter: "peak1_pos", colorbar_label: "E2g · position (cm⁻¹)", hide_noise: true }],
    ["groups", { kind: "groups", model: "m", view: "scree" }, "getFigure", "m"],
    ["spectrum", { kind: "spectrum" }, "getSpectrumPlot", { show_processed: true }],
  ] as const)("draws its figure: %s", async (_, figure, call, request) => {
    page(answer({ figure: figure as Answer["figure"] }));
    open();
    await card(labels.check_fit);
    await waitFor(() => expect(server[call].mock.lastCall?.[0]).toEqual(
      typeof request === "string" ? request : expect.objectContaining(request)));
  });

  it("does not give the colours of its map to a few values far from all the others", async () => {
    page(answer({ figure: { kind: "map", parameter: "peak1_pos", label: "E2g · position (cm⁻¹)", hide_noise: true } }));
    const values = [...Array.from({ length: 60 }, (_, i) => 385 + Math.sin(i) / 2), 394.6];
    server.getHeatmapPlot.mockResolvedValue({ data: [{ type: "heatmap", z: [values] }], layout: {} });
    open();
    await within(await card(labels.check_fit)).findByText("One value is far from all the others and not counted in the colours.");
    const { zmin, zmax } = drawn.figure.data[0];
    expect(zmin).toBeCloseTo(384.5, 2);
    expect(zmax).toBeCloseTo(385.5, 2);
  });

  it("says when its figure cannot be drawn", async () => {
    page(answer({ figure: { kind: "groups", model: "m", view: "scree" } }));
    server.getFigure.mockRejectedValueOnce({ response: { status: 404 } });
    open();
    const shown = await card(labels.check_fit);
    await within(shown).findByText("The figure cannot be drawn");
    click("Try again", shown);
    await within(shown).findByTestId("chart");
  });
});

describe("whole articles", () => {
  const open3 = { unread: [{ material: "WO3", positions: [272, 326, 807] }] };

  it("are read after a click, with their number, and can be stopped", async () => {
    page(answer(open3));
    server.readArticles.mockImplementation(async () => page(answer({ ...open3, reading: { read: 3, of: 8 } })));
    server.stopReading.mockImplementation(async () => page(answer(open3)));
    open();
    const shown = await card(labels.check_fit);
    click("Read open articles about 3 peaks", shown);
    await within(shown).findByText("Reading open articles: 3 of 8");
    expect(screen.getByRole("status").textContent).toBe("Reading open articles");
    expect(server.readArticles.mock.lastCall).toEqual(["a1", expect.objectContaining({ material: "MoS2" })]);
    expect(within(shown).queryByRole("button", { name: /^Read open/ })).toBeNull();
    click("Stop", shown);
    await within(shown).findByRole("button", { name: "Read open articles about 3 peaks" });
    expect(server.stopReading).toHaveBeenCalledWith("a1");
  });

  it("are not read any more when the search on the internet is switched off", async () => {
    page(answer({ id: "a0", question: "old" }), answer({ ...open3, reading: { read: 3, of: 8 } }));
    server.stopReading.mockImplementation(async () => page(answer(open3)));
    open();
    const shown = await card(labels.check_fit);
    fireEvent.click(screen.getByRole("checkbox", { name: /^Search papers on the internet/ }));
    await waitFor(() => expect(within(shown).queryByText(/^Reading open/)).toBeNull());
    expect(server.stopReading.mock.calls).toEqual([["a1"]]);
    expect(server.stopSearches).toHaveBeenCalledTimes(1);           // those of other analyses, and a question that waits
    expect(within(shown).queryByRole("button", { name: /^Read open/ })).toBeNull();
    fireEvent.click(screen.getByRole("checkbox", { name: /^Search papers on the internet/ }));
    within(shown).getByRole("button", { name: /^Read open/ });
    expect(server.stopSearches).toHaveBeenCalledTimes(1);
  });

  it("are counted once for two materials", async () => {
    page(answer({ unread: [{ material: "WO3", positions: [272, 807] }, { material: "BiVO4", positions: [272, 807] }] }));
    open();
    const shown = await card(labels.check_fit);
    within(shown).getByRole("button", { name: "Read open articles about 2 peaks" });
    expect(shown.textContent).toContain("about half a minute for each");
    expect(shown.textContent).toContain("The names of the materials");
  });

  it("change the answer when they were read", async () => {
    page(answer({ ...open3, reading: { read: 0, of: 0 } }));
    open();
    const shown = await card(labels.check_fit);
    within(shown).getByText("Searching open articles…");
    page(answer({ text: "P1 is **bending**", unread: [{ material: "WO3", positions: [326] }], problem: "PubMed Central did not answer." }));
    await waitFor(() => expect(shown.textContent).toContain("P1 is bending"));
    expect(within(shown).getByRole("alert").textContent).toBe("PubMed Central did not answer.");
    within(shown).getByRole("button", { name: "Read open articles about one peak" });
  });

  it("do not make an answer disappear that came meanwhile", async () => {
    page(answer({ ...open3, reading: { read: 1, of: 8 } }));
    give(answer({ id: "a2", function: "list_values", text: "Table" }));
    open();
    await card(labels.check_fit);
    let arrive = (_: unknown) => undefined as void;
    const calls = server.getAssistant.mock.calls.length;
    server.getAssistant.mockReturnValueOnce(new Promise((resolve) => { arrive = resolve; }));
    await waitFor(() => expect(server.getAssistant.mock.calls.length).toBeGreaterThan(calls));
    click(labels.list_values);
    await card(labels.list_values);
    arrive({ labels, cards: ["check_fit", "list_values"], materials: [], answering: null, messages: [answer()] });       // it left before the answer came
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(screen.getAllByRole("article")).toHaveLength(2);
  });

  it("are not offered for an analysis that changed", async () => {
    page(answer({ ...open3, current: false }));
    open();
    expect(within(await card(labels.check_fit)).queryByRole("button", { name: /^Read open/ })).toBeNull();
  });

  it("are looked for on Google Scholar when they are not open", async () => {
    const url = "https://scholar.google.com/scholar?q=WO3+Raman+%22807+cm-1%22";
    page(answer({ text: `Nothing. [[1]](#ref-1) [Search Google Scholar](${url}) and [this](https://example.org).`, sources: [lee] }));
    open();
    const shown = await card(labels.check_fit);
    fireEvent.click(within(shown).getByRole("link", { name: "Search Google Scholar" }));
    expect(openExternal).toHaveBeenCalledWith(url);
    expect(within(shown).queryByRole("link", { name: "this" })).toBeNull();
    click("Copy the answer", shown);
    await waitFor(() => expect(writeText).toHaveBeenCalled());
    expect(writeText.mock.lastCall![0]).toContain("Nothing. [1] and");
  });

  it("nor papers are searched until the user switches it on, once", async () => {
    useAppStore.setState({ searchPapers: useAppStore.getInitialState().searchPapers });
    page(answer({ text: "Papers were not searched.", actions: [{ do: "search_papers", label: "Search papers on the internet" }] }));
    give(answer({ id: "a2", text: "Six papers" }));
    open();
    const shown = await card(labels.check_fit);
    expect(screen.getByRole("checkbox", { name: /^Search papers on the internet/ }).getAttribute("aria-checked")).toBe("false");
    expect(shown.textContent).toMatch(/go to OpenAlex and Europe PMC.*Your spectra and files stay on this computer.*until you switch it off/);
    click("Search papers on the internet", shown);
    await screen.findByText("Six papers");
    expect(server.runAssistant.mock.lastCall).toEqual([expect.objectContaining({ function: "check_fit", instead_of: "a1" }), expect.objectContaining({ papers: true })]);
    expect(screen.getByRole("checkbox", { name: /^Search papers on the internet/ }).getAttribute("aria-checked")).toBe("true");
  });
});

describe("the buttons of an answer", () => {
  const press = async (action: Answer["actions"][number], more: Partial<Answer> = {}) => {
    page(answer({ actions: [action], ...more }));
    give(answer({ id: "a2", text: "Made again" }));
    open();
    click(action.label, await card(more.question || labels[(more.function ?? "check_fit") as keyof typeof labels]));
  };

  it("add a peak where the signal is", async () => {
    await press({ do: "add_peak", label: "Add a peak at 454.0 cm⁻¹", position: 454, width: 21.5 });
    expect(useAppStore.getState().peaks.map((peak) => peak.position)).toEqual([383, 408, 454]);
    expect(useAppStore.getState().peaks[2].width).toBe(21.5);
    expect(navigate).toHaveBeenCalledWith("/fit");
  });

  it("choose the material and answer again", async () => {
    await press({ do: "set_material", label: "WS₂", material: "WS2" }, { question: "what is it?" });
    await screen.findByText("Made again");
    expect(useAppStore.getState().materialName).toBe("WS2");
    expect(server.runAssistant.mock.lastCall).toEqual([
      { function: "check_fit", question: "what is it?", about: undefined, others: [], instead_of: "a1" },
      expect.objectContaining({ material: "WS2" }),
    ]);
  });

  it("make a map and show it", async () => {
    server.calculateCustomParameter.mockResolvedValue({ parameter: "distance", map_results_version: 3 });
    await press({ do: "add_map", label: "Make the map", name: "distance", expression: "peak2_pos - peak1_pos" }, { function: "show_map" });
    await screen.findByText("Made again");
    expect(server.calculateCustomParameter.mock.lastCall![0]).toMatchObject({ name: "distance", expression: "peak2_pos - peak1_pos" });
    expect(ran()).toMatchObject({ function: "show_map", instead_of: "a1" });
  });

  it("open a map on its page", async () => {
    useAppStore.setState({ hideNoise: false });
    await press({ do: "show_on_map", label: "Open it on the Map page", parameter: "peak2_amp", hide_noise: false });
    expect(useAppStore.getState()).toMatchObject({ mapParameter: "peak2_amp", hideNoise: false });
    expect(navigate).toHaveBeenCalledWith("/map");
    // Without the pixels that the answer left out.
    cleanup();
    await press({ do: "show_on_map", label: "Open it on the Map page", parameter: "peak1_pos", hide_noise: true });
    expect(useAppStore.getState()).toMatchObject({ mapParameter: "peak1_pos", hideNoise: true });
  });

  it("lead to another page, or to the list of all workspaces", async () => {
    await press({ do: "open", label: "Open the Crop page", page: "/crop" });
    expect(navigate).toHaveBeenCalledWith("/crop");
    cleanup();
    useUiStore.setState({ start: false });
    await press({ do: "workspaces", label: "Show the workspaces" });
    expect(useUiStore.getState().start).toBe(true);
  });

  it("change the words of a search", async () => {
    await press({ do: "search_again", label: "Change the search", material: "MoS2", words: "strain" }, { function: "find_papers" });
    const field = await screen.findByLabelText<HTMLInputElement>("Words to search");
    expect(field.value).toBe("MoS2 strain");
    fireEvent.change(field, { target: { value: "MoS2 doping" } });
    fireEvent.submit(field.form!);
    await screen.findByText("Made again");
    // The material of the page is not added to what was typed.
    expect(ran()).toEqual({ function: "find_papers", about: { words: "MoS2 doping" }, material: "", instead_of: "a1" });
  });
});
