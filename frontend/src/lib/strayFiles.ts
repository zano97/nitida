/** A file that is dropped where nothing takes it: the window would open it in the place of the program. */
function leave(event: DragEvent) {
  if (event.defaultPrevented || !event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "none";
}

export function stopStrayFiles() {
  window.addEventListener("dragover", leave);
  window.addEventListener("drop", leave);
}
