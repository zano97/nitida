// @vitest-environment jsdom
import { createEvent, fireEvent } from "@testing-library/react";
import { expect, it } from "vitest";
import { stopStrayFiles } from "./strayFiles";

it("does not let the window open a file that is dropped where nothing takes it", () => {
  stopStrayFiles();
  const drag = (type: "dragOver" | "drop", types: string[], taken = false) => {
    const event = createEvent[type](document.body);
    const dataTransfer = { types, files: [], dropEffect: "copy" };
    Object.assign(event, { dataTransfer });
    if (taken) event.preventDefault();
    fireEvent(document.body, event);
    return [event.defaultPrevented, dataTransfer.dropEffect];
  };
  expect([drag("dragOver", ["Files"]), drag("drop", ["Files"])]).toEqual([[true, "none"], [true, "none"]]);
  expect(drag("dragOver", ["Files"], true)).toEqual([true, "copy"]);
  expect(drag("dragOver", ["text/plain"])).toEqual([false, "copy"]);          // a word from one field to another
});
