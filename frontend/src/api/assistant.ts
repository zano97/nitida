import { api } from "./client";

/** A paper an answer stands on. */
export interface Source {
  /** "Lee, Changgu; Yan, Hugen": family names first. */
  authors: string;
  title: string;
  journal: string;
  year: number | null;
  volume: string;
  issue: string;
  pages: string;
  doi: string;
  url: string;
  /** What the answer takes from it. */
  notes: string[];
}

/** What a question or a button is about. */
export interface About {
  peaks?: number[];
  place?: number;
  quantity?: string;
  parameter?: string;
  materials?: string[];
  words?: string;
}

/** A button that changes the analysis or leads to another page. */
export type Action = { label: string } & (
  /** Without a width where the engine did not measure it. */
  | { do: "add_peak"; position: number; width: number | null }
  | { do: "open"; page: string }
  | { do: "workspaces" }
  | { do: "set_material"; material: string }
  | { do: "show_on_map"; parameter: string; hide_noise: boolean }
  | { do: "add_map"; name: string; expression: string }
  | { do: "search_again"; material: string; words: string }
  | { do: "search_papers" }
);

/** What to draw: always from the analysis as it is now. */
export type AnswerFigure =
  | { kind: "fit" }
  | { kind: "spectrum" }
  /** `hide_noise`: the answer leaves out the pixels where the peak is not taller than the noise. */
  | { kind: "map"; parameter: string; label: string; hide_noise: boolean }
  | { kind: "groups"; model: string; view: string };

export interface Answer {
  id: string;
  at: string;
  /** Empty when a button was pressed. */
  question: string;
  function: string;
  about: About;
  /** The other functions the question may have meant. */
  others: string[];
  /** Markdown; [[1]](#ref-1-2) leads to the first source, for its second note. */
  text: string;
  sources: Source[];
  figure: AnswerFigure | null;
  actions: Action[];
  /** What to ask next. */
  choices: { function: string; label: string; about: About }[];
  /** The peaks that whole articles may explain. */
  unread: { material: string; positions: number[] }[];
  /** Why not every article could be read. */
  problem: string;
  /** While articles are read for it; `of` is 0 while they are searched. */
  reading: { read: number; of: number } | null;
  /** The numbers and the figure are those of the analysis as it is now. */
  current: boolean;
}

export interface AssistantState {
  /** The question on the button of every function. */
  labels: Record<string, string>;
  /** The functions to propose. */
  cards: string[];
  /** The materials whose peaks are known. */
  materials: string[];
  /** The question or the button that is being answered now. */
  answering: string | null;
  messages: Answer[];
}

/** What only the page knows. */
export interface AssistantScreen {
  material: string;
  fit_names: string[];
  map_names: string[];
  /** Papers may be searched on the internet. */
  papers: boolean;
}

export interface RunRequest {
  function: string;
  question?: string;
  about?: About;
  /** Instead of the material of the page. */
  material?: string;
  others?: string[];
  /** The answer it takes the place of. */
  instead_of?: string;
}

export function getAssistant() {
  return api.get<AssistantState>("/assistant");
}

/** An answer, or what the question may mean when it is not clear. */
export function askAssistant(question: string, screen: AssistantScreen) {
  return api.post<{ message: Answer | null; guesses: string[] }>("/assistant/ask", { question, screen });
}

export function runAssistant({ material, ...request }: RunRequest, screen: AssistantScreen) {
  return api.post<Answer>("/assistant/run", { ...request, screen: { ...screen, material: material ?? screen.material } });
}

/** Whole articles about the peaks that the abstracts did not explain: in the background, then the answer is written again. */
export function readArticles(id: string, screen: AssistantScreen) {
  return api.post(`/assistant/messages/${id}/reading`, screen);
}

export function stopReading(id: string) {
  return api.del(`/assistant/messages/${id}/reading`);
}

/** Of every analysis, also those that wait for their turn. */
export function stopSearches() {
  return api.del("/assistant/searches");
}

export function deleteAnswer(id: string) {
  return api.del("/assistant/messages/" + id);
}

export function deleteAnswers() {
  return api.del("/assistant/messages");
}

/** Undo the last removal. */
export function restoreAnswers() {
  return api.post("/assistant/messages/restore");
}
