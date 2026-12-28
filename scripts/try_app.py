"""Installs a version over the published one and uses it, as a customer does.

    python scripts/try_app.py <folder of the published installer> <folder of the new one> <folder for pictures>

Made for release.yml, which runs it on Windows and Linux before anything reaches nitida-releases. Not for your
own computer: it installs, ends and removes the Nitida it finds.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from try_engine import Client, files, must, said, spectra

PUBLISHED, NEW = (next(Path(folder).resolve().glob("[Nn]itida_*")) for folder in sys.argv[1:3])
KIND = NEW.suffix                     # .exe, .msi or .deb
WINDOWS = os.name == "nt"
LOCAL = Path(os.environ["LOCALAPPDATA"]) if WINDOWS else Path.home() / ".local/share"
APP = {".exe": LOCAL / "Nitida", ".msi": Path(os.environ.get("ProgramFiles", ""), "Nitida"), ".deb": Path("/usr/lib/Nitida")}[KIND]
PROGRAM = APP / "nitida.exe" if WINDOWS else Path("/usr/bin/nitida")
ANALYSES = LOCAL / "one.nitida/workspaces"
PICTURES = Path(sys.argv[3])
ENGINE = Client(8000)
OPENED: list[subprocess.Popen] = []


def run(*command, right=(0,)) -> str:
    done = subprocess.run([str(part) for part in command], capture_output=True, text=True, errors="replace", timeout=900)
    must(right is None or done.returncode in right, f"{command}: {done.returncode} {done.stdout[-1500:]} {done.stderr[-1500:]}")
    return done.stdout


def wait(what: str, right, seconds: float) -> None:
    begin = time.monotonic()
    while not right():
        if time.monotonic() - begin > seconds:
            picture("not as expected")
            raise SystemExit(f"NOT AS EXPECTED: not after {seconds} s: {what}")
        time.sleep(0.25)
    said(what, begin)


def picture(name: str) -> None:
    """What a customer sees, for whoever looks at the run."""
    try:
        from PIL import ImageGrab
        PICTURES.mkdir(exist_ok=True)
        ImageGrab.grab(xdisplay=os.environ.get("DISPLAY")).save(PICTURES / f"{name}.png")
    except Exception as problem:      # noqa: BLE001 — a picture is not what is being tried
        print(f"no picture: {problem!r}")


def answers(version: str) -> bool:
    try:
        return ENGINE.ask("GET", "/health")["version"] == version
    except OSError:
        return False


def runs(name: str) -> bool:
    for app in OPENED:
        app.poll()                    # Linux lists a program that has ended until somebody asks
    if WINDOWS:
        return name in run("tasklist", "/FI", f"IMAGENAME eq {name}.exe", "/FO", "CSV", "/NH")
    return bool(run("pgrep", "-x", name, right=(0, 1)))


def install(file: Path) -> None:
    begin = time.monotonic()
    run(*{".exe": (file, "/S"), ".msi": ("msiexec", "/i", file, "/qn"), ".deb": ("sudo", "apt-get", "install", "-y", file)}[KIND])
    said(f"{file.name} is installed", begin)


def start(version: str) -> None:
    OPENED.append(subprocess.Popen([str(PROGRAM)]))
    wait(f"{version} is open", lambda: answers(version), 300)


def update(file: Path, version: str) -> None:
    """What the updater does while the app is open (install_inner of tauri-plugin-updater)."""
    begin = time.monotonic()
    if WINDOWS:
        installer = subprocess.Popen([str(file), "/UPDATE", "/P", "/R"] if KIND == ".exe" else
                                     ["msiexec", "/i", str(file), "/passive", "/promptrestart", "AUTOLAUNCHAPP=True"])
        run("taskkill", "/F", "/IM", "nitida.exe", right=None)      # the app ends once the installer has started
        must(installer.wait(900) == 0, f"the installer ended with {installer.returncode}")
        said("updated", begin)
        wait(f"the installer has opened {version}", lambda: answers(version), 300)
    else:
        run("sudo", "dpkg", "-i", file)
        said("updated", begin)
        end()
        start(version)


def close() -> None:
    """The cross of the window."""
    run("taskkill", "/IM", "nitida.exe") if WINDOWS else run("wmctrl", "-c", "Nitida")
    wait("closed, and its engine too", lambda: not runs("nitida") and not runs("nitida-backend"), 20)


def end() -> None:
    """The task manager, or a crash."""
    run("taskkill", "/F", "/IM", "nitida.exe") if WINDOWS else run("pkill", "-9", "-x", "nitida")
    wait("ended, and its engine too", lambda: not runs("nitida") and not runs("nitida-backend"), 20)


def remove() -> None:
    begin = time.monotonic()
    run(*{".exe": (APP / "uninstall.exe", "/S"), ".msi": ("msiexec", "/x", NEW, "/qn"), ".deb": ("sudo", "apt-get", "remove", "-y", "nitida")}[KIND])
    wait("nothing is left of it", lambda: not APP.exists(), 120)
    said("removed", begin)


def its_files() -> set[str]:
    return {str(file.relative_to(APP)) for file in APP.rglob("*") if file.is_file()}


def is_saved(analysis: str) -> None:
    there = {entry["id"]: entry for entry in ENGINE.ask("GET", "/workspaces")["workspaces"]}
    must(analysis in there and there[analysis]["has_fit"], f"the analysis is not there: {there}")


def main() -> int:
    before, version = (file.name.split("_")[1] for file in (PUBLISHED, NEW))
    if not WINDOWS:
        subprocess.Popen(["openbox"])

    install(PUBLISHED)
    start(before)
    time.sleep(10)
    picture("1 published version")
    update(NEW, version)
    time.sleep(10)
    picture("2 updated while it was open")

    ENGINE.load("film.txt", files(spectra())["film.txt"])
    analysis = ENGINE.session
    ENGINE.ask("POST", "/fitting/fit", {"num_peaks": 1, "peaks": [{"position": 520, "width": 5}]})
    close()                           # at once: what is not on the disk yet must get there
    start(version)
    is_saved(analysis)
    end()
    start(version)
    is_saved(analysis)
    close()

    updated = its_files()
    remove()
    must((ANALYSES / analysis).is_dir(), "the analysis went with the app")
    install(NEW)
    must(its_files() == updated, f"the update leaves or lacks files: {sorted(its_files() ^ updated)[:20]}")
    start(version)
    is_saved(analysis)
    time.sleep(10)
    picture("3 installed anew")
    close()
    print("Installed, updated, used, closed and removed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
