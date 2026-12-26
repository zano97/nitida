// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from "vitest";

const post = vi.fn();
const apiPost = vi.fn();
vi.mock("./client", () => ({
  apiClient: { post: (...a: unknown[]) => post(...a) },
  api: { post: (...a: unknown[]) => apiPost(...a), get: vi.fn() },
}));

import { frameSeriesFields, loadFromPath, uploadFile } from "./data";

const file = () => new File(["Frame 1\n100\t5\n"], "BEC_Gr_2.txt", { type: "text/plain" });
const formEntries = (form: FormData) =>
  Object.fromEntries(Array.from(form.entries()).filter(([k]) => k !== "file"));

beforeEach(() => {
  post.mockReset();
  post.mockResolvedValue({ data: { success: true } });
  apiPost.mockReset();
  apiPost.mockResolvedValue({ success: true });
});

describe("frameSeriesFields (frame-series layout override)", () => {
  it("sends nothing for Auto — it is the backend default", () => {
    expect(frameSeriesFields({})).toEqual({});
    expect(frameSeriesFields({ frame_layout: "auto" })).toEqual({});
    // a width typed earlier must not leak out once the user is back on Auto
    expect(frameSeriesFields({ frame_layout: "auto", frame_map_width: 9 })).toEqual({});
  });

  it("sends the layout alone for a collection", () => {
    expect(frameSeriesFields({ frame_layout: "collection", frame_map_width: 9 })).toEqual({
      frame_layout: "collection",
    });
  });

  it("sends map + width, or map alone (square) without a usable width", () => {
    expect(frameSeriesFields({ frame_layout: "map", frame_map_width: 9 })).toEqual({
      frame_layout: "map",
      frame_map_width: 9,
    });
    for (const width of [undefined, 0, -3, 2.5, Number.NaN]) {
      expect(frameSeriesFields({ frame_layout: "map", frame_map_width: width })).toEqual({ frame_layout: "map" });
    }
  });
});

describe("uploadFile", () => {
  it("keeps the multipart form unchanged for Auto", async () => {
    await uploadFile(file(), { data_format: "Auto", frame_layout: "auto", frame_map_width: 9 });
    const [url, form] = post.mock.calls[0];
    expect(url).toBe("/data/upload");
    expect(formEntries(form as FormData)).toEqual({ data_format: "Auto" });
  });

  it("adds frame_layout / frame_map_width as form fields when overridden", async () => {
    await uploadFile(file(), { data_format: "Auto", downsample: 2, frame_layout: "map", frame_map_width: 9 });
    expect(formEntries(post.mock.calls[0][1] as FormData)).toEqual({
      data_format: "Auto",
      downsample: "2",
      frame_layout: "map",
      frame_map_width: "9",
    });

    await uploadFile(file(), { data_format: "Auto", frame_layout: "collection" });
    expect(formEntries(post.mock.calls[1][1] as FormData)).toEqual({
      data_format: "Auto",
      frame_layout: "collection",
    });
  });
});

describe("loadFromPath", () => {
  // The page shows the errors itself.
  const SILENT = { session: undefined, silent: true };

  it("keeps the JSON body unchanged for Auto", async () => {
    await loadFromPath({ file_path: "/data/a.txt", data_format: "Auto", frame_layout: "auto", frame_map_width: 9 });
    expect(apiPost).toHaveBeenCalledWith("/data/load-path", { file_path: "/data/a.txt", data_format: "Auto" }, SILENT);
  });

  it("adds the override to the JSON body", async () => {
    await loadFromPath({ file_path: "/data/a.txt", data_format: "Auto", max_lines: 5000, frame_layout: "map", frame_map_width: 49 });
    expect(apiPost).toHaveBeenLastCalledWith("/data/load-path", {
      file_path: "/data/a.txt",
      data_format: "Auto",
      max_lines: 5000,
      frame_layout: "map",
      frame_map_width: 49,
    }, SILENT);

    await loadFromPath({ file_path: "/data/a.txt", data_format: "Auto", frame_layout: "map" });
    expect(apiPost).toHaveBeenLastCalledWith("/data/load-path", {
      file_path: "/data/a.txt",
      data_format: "Auto",
      frame_layout: "map",
    }, SILENT);
  });

  it("can address another session than the open one", async () => {
    await loadFromPath({ file_path: "/data/a.txt", data_format: "Auto" }, "another");
    expect(apiPost).toHaveBeenLastCalledWith("/data/load-path", expect.anything(), { session: "another", silent: true });
  });
});
