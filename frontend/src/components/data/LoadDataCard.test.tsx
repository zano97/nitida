// @vitest-environment jsdom
/**
 * A failed load must not leave the previous dataset live.
 *
 * The backend drops the session when a parse fails (HTTP 400), but the card's
 * onError only set phase="error": the Data page kept rendering the OLD file's
 * KPIs and sample spectrum, and every pipeline step stayed enabled, behind a
 * red error box. The tester went on fitting a file he thought he had replaced.
 *
 * A 404 (path not found) and a network error never touched the session, so
 * they must NOT wipe it.
 */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// vi.mock factories are hoisted above the module scope, so the spies they
// close over have to be hoisted with them.
const { resetPipeline, resetDatasetQueries, uploadFile, loadFromPath } = vi.hoisted(() => ({
  resetPipeline: vi.fn(),
  resetDatasetQueries: vi.fn(),
  uploadFile: vi.fn(),
  loadFromPath: vi.fn(),
}));

vi.mock("@/store/appStore", () => ({
  useAppStore: (selector: any) => selector({ resetPipeline }),
}));
vi.mock("@/lib/datasetQueries", () => ({ resetDatasetQueries }));
vi.mock("@/api/data", () => ({
  uploadFile: (...args: any[]) => uploadFile(...args),
  loadFromPath: (...args: any[]) => loadFromPath(...args),
  clearData: vi.fn(),
  getDataInfo: vi.fn(async () => ({ loaded: false })),
}));
vi.mock("@/api/system", () => ({ getHealth: vi.fn() }));
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

// The dropzone's file picker cannot be driven from jsdom; this stand-in hands
// the card a file the same way a drop does.
vi.mock("./Dropzone", () => ({
  Dropzone: ({ onFileAccepted }: any) => (
    <button
      type="button"
      data-testid="pick-file"
      onClick={() => onFileAccepted(new File(["junk"], "garbage.txt"))}
    />
  ),
}));

import { LoadDataCard } from "./LoadDataCard";

/** An axios-shaped rejection: what the backend's HTTP `status` answered. */
const httpError = (status: number, detail: string) =>
  Object.assign(new Error(detail), { response: { status, data: { detail } } });

function renderCard() {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={qc}>
      <LoadDataCard />
    </QueryClientProvider>,
  );
}

async function uploadAndFail(error: unknown) {
  uploadFile.mockRejectedValueOnce(error);
  renderCard();
  fireEvent.click(screen.getByTestId("pick-file"));
  fireEvent.click(await screen.findByRole("button", { name: /load file/i }));
  await waitFor(() => expect(uploadFile).toHaveBeenCalled());
  await screen.findByText(/retry upload/i);
}

describe("LoadDataCard error handling", () => {
  beforeEach(() => {
    resetPipeline.mockClear();
    resetDatasetQueries.mockClear();
    uploadFile.mockReset();
    loadFromPath.mockReset();
  });
  afterEach(cleanup);

  it("drops the previous dataset when the upload fails to parse", async () => {
    await uploadAndFail(
      httpError(400, "No rows with 4 tab-separated numbers found."),
    );
    expect(resetPipeline).toHaveBeenCalled();
    expect(resetDatasetQueries).toHaveBeenCalled();
  });

  it("keeps the previous dataset when the upload never reached the backend", async () => {
    await uploadAndFail(new Error("Network Error"));
    expect(resetPipeline).not.toHaveBeenCalled();
    expect(resetDatasetQueries).not.toHaveBeenCalled();
  });
});
