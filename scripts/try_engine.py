"""Uses a packaged engine as the program does, each of its parts once.

    python scripts/try_engine.py backend/dist/nitida-backend

A library that PyInstaller left out, or that one of the systems does not load, shows only in the package.
release.yml runs this on macOS, Windows and Linux before it makes an installer. Needs what
backend/requirements.txt installs. Leaves nothing behind but the cache of UMAP.
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import h5py
import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[1]
PORT = 8123
WEB = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # it is on this computer

SHIFT = np.arange(340.0, 560.0, 0.8)
WIDE, HIGH = 9, 7


def spectra() -> np.ndarray:
    """A film of MoS2 on silicon in three stripes: a thin, a thicker and a bare one."""
    noise = np.random.default_rng(1)
    bands = [np.stack([1 / (1 + (2 * (SHIFT - place) / width) ** 2) for place, width in ((e2g, 4.0), (a1g, 5.0), (520.7, 4.0))])
             for e2g, a1g in ((384.8, 403.2), (383.2, 407.6), (383.2, 407.6))]
    heights = ((300, 400, 900), (800, 1200, 500), (25, 30, 1500))
    stripe = [3 * x // WIDE for _ in range(HIGH) for x in range(WIDE)]
    return np.stack([heights[s] * noise.normal(1, 0.03, 3) @ bands[s] for s in stripe]) + 100 + noise.normal(0, 4, (WIDE * HIGH, len(SHIFT)))


def files(table: np.ndarray) -> dict[str, bytes]:
    """The film, and a part of it in other kinds of files."""
    rows = [f"{i % WIDE}\t{i // WIDE}\t{x:.2f}\t{y:.2f}" for i, line in enumerate(table) for x, y in zip(SHIFT, line)]
    few, matlab, hdf5 = table[::9], io.BytesIO(), io.BytesIO()
    columns = [",".join(["Raman shift (cm-1)", *(f"flake {i}" for i in range(len(few)))])]
    columns += [",".join(f"{value:.2f}" for value in line) for line in np.column_stack([SHIFT, few.T])]
    savemat(matlab, {"wavenumber": SHIFT, "intensities": few})
    with h5py.File(hdf5, "w") as file:
        file["wavenumber"], file["intensity_cube"] = SHIFT, table.reshape(HIGH, WIDE, -1)
    jcamp = ["##TITLE=flake", "##JCAMP-DX=4.24", "##DATA TYPE=RAMAN SPECTRUM", f"##NPOINTS={len(SHIFT)}", "##XYDATA=(XY..XY)",
             *(f"{x:.2f}, {y:.2f}" for x, y in zip(SHIFT, table[0])), "##END="]
    return {"film.txt": "\n".join(["x\ty\tshift\tintensity", *rows]).encode(), "flakes.csv": "\n".join(columns).encode(),
            "flakes.mat": matlab.getvalue(), "film.h5": hdf5.getvalue(), "flake.jdx": "\n".join(jcamp).encode()}


class Client:
    """Asks an engine what the page asks it."""

    def __init__(self, port: int):
        self.port, self.session = port, ""

    def ask(self, method: str, path: str, body=None, kind="application/json"):
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/api{path}", data, method=method, headers={"Content-Type": kind})
        if self.session:
            request.add_header("X-Session-ID", self.session)
        try:
            with WEB.open(request, timeout=300) as answer:
                got = answer.read()
                if path.startswith("/data/upload"):
                    self.session = answer.headers["X-Session-ID"]
                return json.loads(got) if answer.headers.get_content_type() == "application/json" else got
        except urllib.error.HTTPError as problem:
            raise SystemExit(f"{method} {path}: {problem.code} {problem.read()[:500]!r}") from None

    def load(self, name: str, content: bytes) -> dict:
        mark, self.session = uuid.uuid4().hex, ""
        self.ask("POST", "/data/upload", f'--{mark}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n\r\n'.encode()
                 + content + f"\r\n--{mark}--\r\n".encode(), f"multipart/form-data; boundary={mark}")
        return self.ask("GET", "/data/info")

    def finish(self, status: str) -> dict:
        while (now := self.ask("GET", status))["status"] in ("running", "pending", "queued"):
            time.sleep(0.1)
        must(now["status"] == "completed", f"{status}: {now}")
        return now


class Engine(Client):
    """A packaged engine."""

    def __init__(self, folder: Path, data: str, log):
        super().__init__(PORT)
        program, begin = folder / ("nitida-backend.exe" if os.name == "nt" else "nitida-backend"), time.monotonic()
        self.process = subprocess.Popen([str(program)], stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "NITIDA_PORT": str(PORT), "NITIDA_DATA_DIR": data})
        while True:
            try:
                self.health = self.ask("GET", "/health")
                break
            except OSError:
                if self.process.poll() is not None or time.monotonic() - begin > 300:
                    raise SystemExit("The engine does not start.")
                time.sleep(0.2)
        said(f"ready ({self.health['version']})", begin)

    def close(self) -> None:
        begin = time.monotonic()
        self.ask("POST", "/shutdown")
        must(self.process.wait(20) == 0, f"ended with {self.process.returncode}")
        said("closed", begin)


def said(what: str, begin: float) -> None:
    print(f"{time.monotonic() - begin:7.2f} s  {what}", flush=True)


def must(right, what) -> None:
    if not right:
        raise SystemExit(f"NOT AS EXPECTED: {what}")


def use(engine: Engine) -> str:
    """Returns the last result of the multivariate analysis."""
    version = json.loads((ROOT / "frontend/src-tauri/tauri.conf.json").read_text("utf-8"))["version"]
    must(engine.health["version"] == version and engine.health["bundled"], (engine.health, version))
    readers = engine.ask("GET", "/status")
    must(readers["lmfit_available"] and all(readers["file_formats"].values()), readers)
    must(all((there := engine.ask("GET", "/mva/capabilities")).values()), there)

    samples = files(spectra())
    for name, number in ("flakes.csv", 7), ("flakes.mat", 7), ("flake.jdx", 1), ("film.h5", 63), ("film.txt", 63):
        begin = time.monotonic()
        info = engine.load(name, samples[name])
        must(info["num_spectra"] == number, (name, info))
        said(f"{name}: {info['data_mode']} of {number}", begin)

    begin = time.monotonic()
    for method in "polynomial", "arPLS", "rolling_ball", "rubberband", "SNIP":
        engine.ask("POST", "/background/preview", {"params": {"method": method}})
    engine.ask("POST", "/background/apply", {"params": {"method": "arPLS"}})
    found = engine.ask("POST", "/fitting/detect", {"num_peaks": 3})["peaks"]
    must(np.allclose(sorted(p["position"] for p in found), (383.2, 407.6, 520.7), atol=1), found)      # in the middle of the film
    model = {"num_peaks": 3, "peak_shape": "lorentzian", "peaks": [{"position": p["position"], "width": 5} for p in found]}
    for method in "curve_fit", "lmfit":
        fit = engine.ask("POST", "/fitting/fit", {**model, "method": method})
        must(fit["stats"]["r_squared"] > 0.99, fit["stats"])
    said("backgrounds, peaks, fits", begin)
    begin = time.monotonic()
    engine.ask("POST", "/map/analyze", {**model, "method": "lmfit"})
    engine.finish("/map/status")
    must(engine.ask("GET", "/map/results")["info"]["pixels_fitted"] == 63, "pixels are missing")
    engine.ask("POST", "/viz/heatmap-plot", {"parameter": "peak1_pos"})
    for path, body in ("/fitting/export-results", {}), ("/viz/export-data", {"format": "excel", "scope": "all"}):
        must(engine.ask("POST", path, body)[:2] == b"PK", f"{path} gives no workbook")
    said("map, workbooks", begin)

    matrix = engine.ask("POST", "/mva/feature-matrix/build", {"mode": "full_spectra"})["feature_matrix_id"]
    columns = np.arange(63) % WIDE
    classes = [{"name": name, "row_ids": np.flatnonzero(where).tolist()} for name, where in (("thin", columns < 3), ("thick", columns >= 3))]
    runs = [("pca", {})]
    runs += [("decomposition", {"method": m}) for m in ("nmf", "vca", "mcr")]
    runs += [("embedding", {"method": "umap"}), ("embedding", {"method": "tsne", "tsne_perplexity": 10})]
    runs += [("clustering", {"algorithm": a, "hdbscan_min_cluster_size": 5} if a == "hdbscan" else {"algorithm": a})
             for a in ("kmeans", "gmm", "agglomerative", "hdbscan", "spectral")]
    runs += [("plsda", {"method": m, "classes": classes, "cv_folds": 3})
             for m in ("plsda", "svm", "random_forest", "logistic_regression", "knn", "gradient_boosting")]
    runs += [("correlation", {"targets": [{"name": "E2g", "value": "peak1_pos"}]})]
    for path, body in runs:
        begin = time.monotonic()
        result = engine.ask("POST", f"/mva/{path}/run", {"feature_matrix_id": matrix, **body})["job_id"]
        engine.finish(f"/mva/status/{result}")
        for view in engine.ask("GET", f"/mva/model/{result}")["views"]:
            engine.ask("GET", f"/mva/figure/{result}?view={view}")
        must(engine.ask("POST", f"/mva/model/{result}/export", {})[:2] == b"PK", f"{path} gives no workbook")
        said(" ".join([path, *(v for v in body.values() if isinstance(v, str))]), begin)

    begin = time.monotonic()
    screen = {"material": "MoS2", "fit_names": ["", "", ""], "map_names": ["", "", ""], "papers": False}
    for question, function in ("Can this fit be trusted?", "check_fit"), ("Mostrami la mappa della posizione del primo picco", "show_map"):
        answer = engine.ask("POST", "/assistant/ask", {"question": question, "screen": screen})["message"]
        must(answer and answer["function"] == function, (question, answer))
    said("assistant", begin)
    return result


def main() -> int:
    folder = Path(sys.argv[1]).resolve()
    must(list(folder.rglob("cacert.pem")), "the certificates for the search for papers are missing")
    with tempfile.TemporaryDirectory(prefix="nitida-try-", ignore_cleanup_errors=True) as place:
        path = Path(place, "engine.log")
        engine = None
        try:
            with open(path, "wb") as log:
                engine = Engine(folder, os.path.join(place, "data"), log)
                result, session = use(engine), engine.session
                engine.close()
                engine = Engine(folder, os.path.join(place, "data"), log)         # everything is there again
                saved = {entry["id"]: entry for entry in engine.ask("GET", "/workspaces")["workspaces"]}
                must(len(saved) == 5 and all(saved[session][what] for what in ("has_fit", "has_map", "has_multivariate")), saved)
                engine.session = session
                must(result in engine.ask("GET", "/data/info")["mva_results"], "the last result is not there after a new start")
                engine.close()
            must(not re.search(r"Traceback|ImportError|ModuleNotFoundError", path.read_text("utf-8", "replace")), "the engine reports an error")
        except BaseException:
            print("---- what the engine wrote:\n" + path.read_text("utf-8", "replace")[-6000:], file=sys.stderr, flush=True)
            raise
        finally:
            if engine and engine.process.poll() is None:
                engine.process.kill()
    print("The packaged engine does everything.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
