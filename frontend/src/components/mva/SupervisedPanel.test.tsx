// @vitest-environment jsdom
/** The classes hold the numbers of the spectra as they come in the file, however they are made. */
import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const server = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  return { getDataInfo: vi.fn(), getMapResults: vi.fn(), getValues: vi.fn(), buildFeatures: vi.fn(), runMethod: vi.fn(), getJob: vi.fn() };
});
const toast = vi.hoisted(() => ({ error: vi.fn() }));
vi.mock("@/api/mva", () => server);
vi.mock("@/api/data", () => server);
vi.mock("@/api/map", () => server);
vi.mock("sonner", () => ({ toast }));
vi.mock("@/components/charts/PlotlyChart", async () => (await import("./testing")).recordedCharts);
vi.mock("@/components/ui/select", async () => (await import("./testing")).nativeSelect);

import { button, choose, press, renderMap, results, type } from "@/components/map/testing";
import { useAppStore } from "@/store/appStore";
import { classesBetween, numbersIn } from "./ClassWizard";
import { INITIAL_MVA } from "./state";
import { SupervisedPanel } from "./SupervisedPanel";
import { dataInfo, features } from "./testing";

const COUNT = dataInfo.num_spectra!;
/** The FWHM of every pixel, by its number. */
const fwhm = [5, 9, null, 6, 7, 5, 9, 8, 6, 7, 5];
const classes = () => useAppStore.getState().mva.supervised.classes.map(({ name, row_ids }) => [name, row_ids]);
const write = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
const add = (name: string, ranges: string) => {
  write("Name of the class", name);
  write("Numbers of the spectra", ranges);
  press("Add");
};

beforeEach(() => {
  [...Object.values(server), toast.error].forEach((request) => request.mockReset());
  server.getDataInfo.mockResolvedValue(dataInfo);
  server.getMapResults.mockResolvedValue(results);
  server.getValues.mockResolvedValue({ values: fwhm });
  server.runMethod.mockResolvedValue({ job_id: "classes-1" });
  server.getJob.mockResolvedValue({ status: "running", message: "", error: null });
  server.buildFeatures.mockResolvedValue(features);
  useAppStore.setState({ mva: INITIAL_MVA });
});
afterEach(cleanup);

describe("classes", () => {
  beforeEach(() => void renderMap(<SupervisedPanel count={COUNT} />));

  it("by numbers, one after the other", () => {
    add(" low ", "0-3, 7");
    add("high", "10; 8 – 9");
    expect(classes()).toEqual([["low", [0, 1, 2, 3, 7]], ["high", [10, 8, 9]]]);
    expect(screen.getByLabelText<HTMLInputElement>("Numbers of the spectra").value).toBe("");
    press("Remove low");
    expect(classes()).toEqual([["high", [10, 8, 9]]]);
  });

  it("not of spectra that do not exist: what was typed stays", () => {
    add("low", "0-11");
    expect(toast.error).toHaveBeenCalledWith("The spectra are numbered from 0 to 10: there is no 11.");
    expect([classes(), screen.getByLabelText<HTMLInputElement>("Numbers of the spectra").value]).toEqual([[], "0-11"]);
  });

  it("of equal size, in the order of the file", () => {
    press("Split evenly");
    type("Number of classes", "3");
    write("Names of the classes", "low, , high");
    press("Split 11 spectra");
    expect(classes()).toEqual([["low", [0, 1, 2, 3]], ["Class 2", [4, 5, 6, 7]], ["high", [8, 9, 10]]]);
  });

  it("by a parameter: with the values that the server gives for every spectrum", async () => {
    press("By parameter");
    await waitFor(() => expect(screen.getAllByRole("option").length).toBeGreaterThan(5));
    choose("Parameter", "peak1_fwhm");
    // Half of them on each side.
    expect((await screen.findByLabelText<HTMLInputElement>("Limit 1")).value).toBe("7");
    expect(server.getValues).toHaveBeenCalledWith("peak1_fwhm");
    expect(screen.getByText(/The values go from 5 to 9\. 1 pixel without a value will be in no class\.$/)).toBeTruthy();
    press("Make the classes");
    expect(classes()).toEqual([["E2g · FWHM below 7", [0, 3, 5, 8, 10]], ["E2g · FWHM from 7 on", [1, 4, 6, 7, 9]]]);

    press("Limit");
    type("Limit 1", "5,5");
    type("Limit 2", "8");
    press("Make the classes");
    expect(classes()).toEqual([
      ["E2g · FWHM below 5.5", [0, 5, 10]], ["E2g · FWHM from 5.5 to 8", [3, 4, 8, 9]], ["E2g · FWHM from 8 on", [1, 6, 7]],
    ]);

    // Nothing changes when a class would be empty.
    type("Limit 1", "4");
    press("Make the classes");
    expect(toast.error).toHaveBeenCalledWith("No spectrum has a value below 4. The values go from 5 to 9.");
    expect(classes()).toHaveLength(3);
    press("Remove limit 1");
    press("Make the classes");
    expect(classes()[0]).toEqual(["E2g · FWHM below 8", [0, 3, 4, 5, 8, 9, 10]]);
  });
});

describe("classes of a collection", () => {
  const spectrum = (name: string) => screen.getByRole<HTMLButtonElement>("button", { name });

  it("by the names that the file gives, each spectrum in one class", async () => {
    server.getDataInfo.mockResolvedValue({
      ...dataInfo, data_mode: "collection", num_spectra: 4, has_map_results: false, spectrum_names: ["1L a", "bulk a", "1L b", "bulk b"],
    });
    renderMap(<SupervisedPanel count={4} />);
    fireEvent.click(await screen.findByRole("button", { name: "0 1L a" }));
    expect(screen.queryByRole("button", { name: "By parameter" })).toBeNull();       // there is no map to have parameters
    write("Name of the class", "thin");
    ["1 bulk a", "2 1L b", "1 bulk a"].forEach((name) => fireEvent.click(spectrum(name)));   // the second one was a mistake
    expect(screen.getByLabelText<HTMLInputElement>("Numbers of the spectra").value).toBe("0, 2");
    expect(spectrum("2 1L b").getAttribute("aria-pressed")).toBe("true");
    press("Add");
    expect(classes()).toEqual([["thin", [0, 2]]]);
    expect([spectrum("0 1L a").disabled, spectrum("1 bulk a").disabled]).toEqual([true, false]);
    // While what was typed is no list of numbers, a click must not throw it away.
    write("Numbers of the spectra", "1, x");
    expect(spectrum("1 bulk a").disabled).toBe(true);
    add("thick", "1, 3");
    expect(classes()).toEqual([["thin", [0, 2]], ["thick", [1, 3]]]);
  });
});

describe("the run", () => {
  const twoClasses = [{ name: "A", row_ids: [0, 1, 2, 3] }, { name: "B", row_ids: [4, 5, 6] }];

  it("needs two classes", () => {
    renderMap(<SupervisedPanel count={COUNT} />);
    add("low", "0-3");
    expect(screen.getByText("Add at least two classes.")).toBeTruthy();
    expect(button("Run PLS-DA").disabled).toBe(true);
    add("high", "4-6");
    expect(button("Run PLS-DA").disabled).toBe(false);
  });

  it("asks for the chosen method, with folds that every class can fill", async () => {
    useAppStore.getState().setMva({ supervised: { classes: twoClasses } });
    renderMap(<SupervisedPanel count={COUNT} />);
    press(/^SVM/);
    choose("Kernel", "linear");
    type("C (cost of an error)", "0,5");
    fireEvent.click(screen.getByRole("checkbox"));
    type("Permutations", "50");
    expect(screen.getByLabelText<HTMLInputElement>("Folds of the cross-validation").value).toBe("3");
    press("Run SVM");
    await waitFor(() => expect(server.runMethod).toHaveBeenCalled());
    const [path, body] = server.runMethod.mock.lastCall!;
    expect(path).toBe("plsda");
    expect(body).toMatchObject({
      method: "svm", svm: { kernel: "linear", C: 0.5 }, cv_folds: 3, cv_repeats: 1, permutation_test: 50, classes: twoClasses,
    });
  });
});

describe("classes made by a parameter, when the map is calculated again", () => {
  const CHANGED = /^The map has changed since these classes were made from it/;
  const GONE = "These classes were made from a parameter that the map no longer has.";
  /** The page with these values of the parameter, after the classes were made. */
  const later = async (values: (number | null)[], parameters = results.available_parameters) => {
    cleanup();
    server.getValues.mockClear();
    server.getValues.mockResolvedValue({ values });
    server.getMapResults.mockResolvedValue({ ...results, map_results_version: 9, available_parameters: parameters });
    renderMap(<SupervisedPanel count={COUNT} />);
    await waitFor(() => expect(screen.queryByText(GONE) || server.getValues.mock.calls.length).toBeTruthy());
    await new Promise((resolve) => setTimeout(resolve, 20));
  };
  beforeEach(async () => {
    renderMap(<SupervisedPanel count={COUNT} />);
    press("By parameter");
    await waitFor(() => expect(screen.getAllByRole("option").length).toBeGreaterThan(5));
    choose("Parameter", "peak1_fwhm");
    await screen.findByLabelText("Limit 1");
    press("Make the classes");
    expect(screen.queryByText(CHANGED)).toBeNull();
  });

  it("stay as they are, and the page says when they would have other spectra", async () => {
    const before = classes();
    await later(fwhm.map((value) => value && value + 3));
    expect(await screen.findByText(CHANGED)).toBeTruthy();
    expect(classes()).toEqual(before);
    // The class that would be the same is no reason to say something.
    press("Remove E2g · FWHM below 7");
    expect(screen.getByText(CHANGED)).toBeTruthy();
    press("Remove E2g · FWHM from 7 on");
    expect(screen.queryByText(CHANGED)).toBeNull();
  });

  it("there is nothing to say when they would be the same", async () => {
    await later(fwhm.map((value) => value && value + 0.1 * Math.sign(value - 6.9)));
    expect([screen.queryByText(CHANGED), screen.queryByText(GONE)]).toEqual([null, null]);
    // Nor about the ones that the user added.
    press("Manual ranges");
    add("mine", "2");
    expect(screen.queryByText(CHANGED)).toBeNull();
  });

  it("or when the map does not have that parameter any more", async () => {
    await later(fwhm, results.available_parameters.filter((parameter) => !parameter.startsWith("peak1")));
    expect(await screen.findByText(GONE)).toBeTruthy();
  });
});

it("says that the parameters are the ones of the spectra before", async () => {
  server.getMapResults.mockResolvedValue({ ...results, stale: true });
  renderMap(<SupervisedPanel count={COUNT} />);
  press("By parameter");
  expect(await screen.findByText(/changed after the map analysis: its parameters are those of the spectra before/)).toBeTruthy();
});

it("without a map there is no parameter to make classes of", async () => {
  server.getDataInfo.mockResolvedValue({ ...dataInfo, data_mode: "collection", has_map_results: false });
  renderMap(<SupervisedPanel count={COUNT} />);
  press("By parameter");
  expect(screen.getByText(/^The parameters are the result of the map analysis/)).toBeTruthy();
});

it.each([
  ["3", [3]], ["0-2", [0, 1, 2]], ["2-0", [0, 1, 2]], ["1, 1; 1-2", [1, 2]], [" 4 - 5 ,", [4, 5]],
  ["10", [10]], ["11", "The spectra are numbered from 0 to 10: there is no 11."],
  ["0-99999999999", "The spectra are numbered from 0 to 10: there is no 99999999999."],
  ["1.5", '"1.5" is not a number, nor a range like 0-99.'], ["-3", '"-3" is not a number, nor a range like 0-99.'],
  ["1 2", '"1 2" is not a number, nor a range like 0-99.'],
])("the numbers in %j", (text, numbers) => {
  expect(numbersIn(text, COUNT)).toEqual(numbers);
});

it("a value that is equal to a limit is above it, and limits may come in any order", () => {
  expect(classesBetween([3, 1, null, 2, 0], [2, 1, 2], "peak1_pos")).toEqual([
    { name: "below 1", row_ids: [4], made_by: { parameter: "peak1_pos", below: 1 } },
    { name: "from 1 to 2", row_ids: [1], made_by: { parameter: "peak1_pos", from: 1, below: 2 } },
    { name: "from 2 on", row_ids: [0, 3], made_by: { parameter: "peak1_pos", from: 2 } },
  ]);
});
