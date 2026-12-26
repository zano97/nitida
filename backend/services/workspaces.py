"""
Workspaces: every analysis is saved on disk by itself and comes back after a restart.

One workspace is one session, and the name of its folder is the id of the session:

    workspace.json      the header: name, summary, and which part files are the valid ones
    data-1.npz          the parts (see PARTS); a part file is written once, never changed
    state-4.npz
    result-5.npz        a part for every result of the Multivariate page: its name in the header is the id of the result

A save writes the parts that changed to new files and then replaces the header. That is the
moment it counts: a crash or a power cut leaves the version before or the one after, never a
mix. Nothing is pickled: a file from somebody else can hold wrong numbers, but no program.
"""

from __future__ import annotations

import errno
import io
import itertools
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid
import zipfile
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

import numpy as np
import pandas as pd

from core.preprocess import Processed
from services.map_service import MapJob
from services.preview import preview_of

logger = logging.getLogger(__name__)

FORMAT = 1
HEADER = "workspace.json"
PARTS = ("data", "fit", "map", "state", "ui")
_PART_FILE = re.compile(rf"(?:{'|'.join(PARTS)}|result)-(\d+)\.npz")
# To be raised when a method gives other things than before (test_multivariate_jobs.py lists them): older results are
# then left out, and the page says that the method has to be run again.
RESULT_FORMAT = 1

DAMAGED = "This workspace is damaged and cannot be opened."
INCOMPLETE = "This workspace is incomplete and cannot be opened."
FILE_MISSING = "A file of this workspace is missing or damaged, so it cannot be opened."
NOT_ALLOWED = "Nitida is not allowed to read the files of this workspace."
NOT_READ = "The disk could not read this workspace. Try again."
NEWER = "This workspace was made by a newer version of Nitida. Update Nitida to open it."
NO_MEMORY = "There is not enough memory to open this workspace. Close other programs and try again."


class WorkspaceError(Exception):
    """A workspace that cannot be opened. The message is for the user."""


def data_folder() -> Optional[Path]:
    """Where the program keeps the data of this user; None on a shared development server."""
    chosen = os.environ.get("NITIDA_DATA_DIR")
    if chosen:
        return Path(chosen)
    if os.environ.get("SPECTRA_BUNDLED") != "1":
        return None
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "one.nitida"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def is_id(text: Any) -> bool:
    """Only what ``uuid4`` prints: an id is also the name of a folder."""
    try:
        return str(uuid.UUID(text)) == text
    except (AttributeError, TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Values <-> JSON and arrays
# ---------------------------------------------------------------------------

def _pack(value: Any, arrays: List[np.ndarray]) -> Any:
    """``value`` as JSON; its arrays are collected in ``arrays``, each one once.

    JSON has no tuples, no numbers as keys and no numpy types. They are marked, so that what
    comes back equals what was saved: "is this fit stale?" is answered by comparing values.
    """
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, np.ndarray):
        number = next((i for i, known in enumerate(arrays) if known is value), len(arrays))
        if number == len(arrays):
            arrays.append(value)
        return {"#array": number}
    if isinstance(value, np.generic) and value.dtype.kind in "biufU":      # not dates: they would not come back
        return {"#number": [value.dtype.str, value.item()]}
    if isinstance(value, dict):
        if all(type(key) is str and not key.startswith("#") for key in value):
            return {key: _pack(item, arrays) for key, item in value.items()}
        return {"#dict": [[_pack(key, arrays), _pack(item, arrays)] for key, item in value.items()]}
    if isinstance(value, tuple):
        return {"#tuple": [_pack(item, arrays) for item in value]}
    if isinstance(value, list):
        return [_pack(item, arrays) for item in value]
    raise TypeError(f"a value of the type {type(value).__name__} cannot be saved")


def _unpack(value: Any, arrays: List[np.ndarray]) -> Any:
    if isinstance(value, list):
        return [_unpack(item, arrays) for item in value]
    if not isinstance(value, dict):
        return value
    mark, content = next(iter(value.items()), (None, None))
    if mark == "#array":
        return arrays[content]
    if mark == "#number":
        return np.dtype(content[0]).type(content[1])
    if mark == "#tuple":
        return tuple(_unpack(content, arrays))
    if mark == "#dict":
        return {_unpack(key, arrays): _unpack(item, arrays) for key, item in content}
    return {key: _unpack(item, arrays) for key, item in value.items()}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _sync(descriptor: int) -> None:
    """Wait until it is on the disk itself: a power cut empties every cache on the way."""
    if sys.platform == "darwin":                # os.fsync stops at the cache of the drive
        import fcntl
        with suppress(OSError):                 # some network folders do not know it
            fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)
            return
    os.fsync(descriptor)


def _sync_folder(folder: Path) -> None:
    """The same for the names in a folder. Windows and some network folders cannot do it: a
    power cut may then bring back the version before, which is complete too."""
    with suppress(OSError):
        descriptor = os.open(folder, os.O_RDONLY)
        try:
            _sync(descriptor)
        finally:
            os.close(descriptor)


def _patiently(action, *args, **options) -> None:
    """On Windows a virus scanner may hold a file that was just written, for a moment: it cannot
    be replaced, or its folder is not empty although it was deleted."""
    deadline = time.monotonic() + 1.0
    while True:
        try:
            return action(*args, **options)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EPERM, errno.ENOTEMPTY) or time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def _write_part(path: Path, content: Any) -> int:
    """Write a part file completely. Returns its size."""
    arrays: List[np.ndarray] = []
    text = json.dumps(_pack(content, arrays)).encode("ascii")
    with open(path, "wb") as file:
        with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            with archive.open("content.json", "w", force_zip64=True) as member:
                member.write(text)
            for number, array in enumerate(arrays):
                with archive.open(f"{number}.npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, array, allow_pickle=False)
        file.flush()
        _sync(file.fileno())
    return path.stat().st_size


def _read_part(path: Path) -> Any:
    # Read at once: an error with a number then comes from the disk, never from a damaged file.
    with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as archive:
        arrays = []
        for number in range(len(archive.namelist()) - 1):
            with archive.open(f"{number}.npy") as member:
                arrays.append(np.lib.format.read_array(member, allow_pickle=False))
                member.read()                   # to the end: only there the checksum is verified
        return _unpack(json.loads(archive.read("content.json")), arrays)


def _copy(source: Path, target: Path) -> None:
    with open(source, "rb") as old, open(target, "wb") as new:
        shutil.copyfileobj(old, new)
        new.flush()
        _sync(new.fileno())


def _commit(folder: Path, header: Dict[str, Any]) -> None:
    """Make a header the valid one. The files it names must be complete."""
    temporary = folder / f"{HEADER}.tmp"
    with open(temporary, "wb") as file:
        file.write(json.dumps(header, indent=1).encode("ascii"))
        file.flush()
        _sync(file.fileno())
    _patiently(os.replace, temporary, folder / HEADER)


def _remove(folder: Path) -> None:
    def failed(_function, _path, error):
        # macOS removes its own "._" files together with the ones they belong to.
        if not isinstance(error, FileNotFoundError):
            raise error
    _patiently(shutil.rmtree, folder, onexc=failed)


def _files_in(folder: Path) -> Dict[str, os.stat_result]:
    """The files of a workspace. A save may delete some of them in this very moment."""
    found = {}
    for item in os.scandir(folder):
        with suppress(FileNotFoundError):
            if item.is_file():
                found[item.name] = item.stat()
    return found


# What every version of the header has, whatever is added to it later.
_HEADER_FIELDS = {"name": str, "named_by_user": bool, "created": str, "modified": str,
                  "summary": dict, "parts": dict, "sizes": dict}


def _read_header(folder: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The header of a workspace (None: unreadable) and why it cannot be opened (None: it can)."""
    try:
        header = json.loads((folder / HEADER).read_bytes())
        newer = header["format"] > FORMAT
        readable = all(isinstance(header.get(name), kind) for name, kind in _HEADER_FIELDS.items())
    except FileNotFoundError:
        return None, INCOMPLETE
    except PermissionError:
        return None, NOT_ALLOWED
    except OSError:                             # the disk: it may work the next time
        return None, NOT_READ
    except Exception:  # noqa: BLE001 - a damaged file can raise anything
        return None, DAMAGED
    if newer:
        return header if readable else None, NEWER
    if not readable:
        return None, DAMAGED
    header["parts"] = {part: name for part, name in header["parts"].items() if part in PARTS or is_id(part)}
    # The names come from a file: nothing outside the folder may be read or deleted with them.
    if "data" not in header["parts"] or not all(
            _PART_FILE.fullmatch(str(name)) for name in header["parts"].values()):
        return None, DAMAGED
    return header, None


def _tidy(folder: Path) -> None:
    """Delete the files that the header on disk does not name: they belong to older versions,
    or to a save that failed."""
    header, problem = _read_header(folder)
    if problem not in (None, INCOMPLETE):
        return
    needed = (HEADER, *header["parts"].values()) if header else ()
    for name in os.listdir(folder):
        if name not in needed and (_PART_FILE.fullmatch(name) or name == f"{HEADER}.tmp"):
            with suppress(OSError):             # open in another program: at the next save
                os.unlink(folder / name)


# ---------------------------------------------------------------------------
# A session <-> its parts
# ---------------------------------------------------------------------------

# What is saved, by the names of SessionData, besides the results of the Multivariate page. The rest is
# working memory: caches, the features and jobs of that page, a running map analysis, locks.
FIT = ("fit_params", "fit_info", "fit_spectrum")
MAP = ("map_info", "map_failed", "refitted_points", "custom_parameter_expressions")
CHAT = ("chat_history", "papers_read")
STATE = (
    "data_name", "data_format", "data_mode", "data_metadata", "custom_sample_coords",
    "background_params", "background_subtracted", "excluded_regions", "cosmic_ray_removal",
    "crop_min", "crop_max", "fit_method", "peak_shape", "num_peaks",
    "settings_for_next_file",
)
COUNTERS = ("map_results_version", "mva_version")       # in the header: they change with any part
_JOB = ("id", "status", "progress", "message")


def _columns(data: pd.DataFrame) -> Dict[str, Any]:
    index = data.index
    return {
        "columns": {name: data[name].to_numpy() for name in data.columns},
        "index": [index.start, index.stop, index.step] if isinstance(index, pd.RangeIndex) else index.to_numpy(),
    }


def _dataset(saved: Dict[str, Any]) -> pd.DataFrame:
    index = saved["index"]
    index = pd.RangeIndex(*index) if isinstance(index, list) else pd.Index(index)
    return pd.DataFrame(saved["columns"], index=index, copy=False)


def _grid(table: pd.DataFrame) -> Dict[str, Any]:
    cells = table.to_numpy()
    return {
        "y": table.index.to_numpy(), "x": table.columns.to_numpy(),
        "names": [table.index.name, table.columns.name],
        "cells": cells.tolist() if cells.dtype == object else cells,        # popt_json is text
    }


def _table(grid: Dict[str, Any]) -> pd.DataFrame:
    y, x = (pd.Index(grid[axis], name=name) for axis, name in zip("yx", grid["names"]))
    cells = grid["cells"]
    return pd.DataFrame(cells, index=y, columns=x, dtype=object if isinstance(cells, list) else None)


def _state(session) -> Dict[str, Any]:
    job = session.map_job
    ended = job is not None and job.status != "running"
    return {**{name: getattr(session, name) for name in STATE},
            "map_job": {name: getattr(job, name) for name in _JOB} if ended else None}


def _marks(session) -> Dict[str, Optional[tuple]]:
    """For every part something that stays the same as long as its content does.

    None: the session has no such part. Datasets, fits, messages and results are replaced, never
    modified in place, so the object itself is the mark.
    """
    arrays: List[np.ndarray] = []
    text = json.dumps(_pack(_state(session), arrays))
    return {
        "data": (session.data,),
        "fit": None if session.fit_params is None else tuple(getattr(session, name) for name in FIT),
        "map": None if session.map_results is None else (session.map_results_version,),
        "state": (text, *arrays, *(one for name in CHAT for one in getattr(session, name))),
        "ui": (session.ui,) if session.ui else None,
        **{model["model_id"]: (model,) for model in session.get_mva_registry().all()},
    }


def _same(old: Optional[tuple], new: Optional[tuple]) -> bool:
    if old is None or new is None:
        return old is new
    return len(old) == len(new) and all(
        a is b or (type(a) in (int, str) and type(a) is type(b) and a == b) for a, b in zip(old, new))


def _content(session, part: str) -> Any:
    """What the file of a part holds. The dictionaries and lists that are modified in place
    are copied: they are written when the session is already in use again."""
    if part == "data":
        return _columns(session.data)
    if part == "fit":
        return {name: getattr(session, name) for name in FIT}
    if part == "map":
        return {
            "map_results": {name: _grid(table) for name, table in session.map_results.items()},
            "map_info": session.map_info,
            "map_failed": dict(session.map_failed),
            "refitted_points": {pixel: dict(entry) for pixel, entry in session.refitted_points.items()},
            "custom_parameter_expressions": dict(session.custom_parameter_expressions),
        }
    if part == "state":
        return {**_state(session), **{name: list(getattr(session, name)) for name in CHAT}}
    return session.ui


def _result(model: Dict[str, Any]) -> Dict[str, Any]:
    """A result for its file. The places and the names of the spectra are those of the dataset."""
    artifact = {name: value for name, value in model["artifact"].items() if name not in ("index", "called")}
    return {**model, "artifact": artifact, "format": RESULT_FORMAT}


def _model(session, saved: Dict[str, Any]) -> Dict[str, Any]:
    if saved.pop("format") != RESULT_FORMAT:
        raise ValueError("made by another version")
    index = session.spectra if session.data_mode == "map" else None
    called = session.data_metadata.get("spectrum_names")
    return {**saved, "artifact": {**saved["artifact"], "index": index, "called": called}}


def _restore(session, header: Dict[str, Any], parts: Dict[str, Any]) -> None:
    """Fill a new session. What an older version did not save keeps its default."""
    session.data = _dataset(parts["data"])
    fit, results, state = (parts.get(part, {}) for part in ("fit", "map", "state"))
    for content, names in ((fit, FIT), (results, MAP), (state, STATE + CHAT), (header, COUNTERS)):
        for name in names:
            if name in content:
                setattr(session, name, content[name])
    if session.fit_spectrum is not None:
        session.fit_spectrum = Processed(*session.fit_spectrum)
    if "map_results" in results:
        session.map_results = {name: _table(grid) for name, grid in results["map_results"].items()}
    if state.get("map_job"):
        session.map_job = MapJob()
        for name in _JOB:
            setattr(session.map_job, name, state["map_job"][name])
    session.ui = parts.get("ui", {})
    session.name = header["name"] if header["named_by_user"] else None
    session.created, session.modified = header["created"], header["modified"]
    session.preview = (None, header["summary"].get("preview"))      # until the next save makes it again


def _describe(session) -> Dict[str, Any]:
    """The part of the header that the list shows. Asked for at every look at the list: only what
    is known already."""
    index = session.spectra
    return {
        "name": session.title,
        "named_by_user": session.name is not None,
        "created": session.created,
        "modified": session.modified,
        "summary": {
            "file": session.data_name,
            "data_mode": None if index is None else session.data_mode,
            "num_spectra": 0 if index is None else len(index),
            "grid": [len(index.xs), len(index.ys)] if index is not None and session.data_mode == "map" else None,
            "has_background": session.background_subtracted,
            "has_crop": session.crop_min is not None or session.crop_max is not None,
            "has_fit": session.fit_params is not None,
            "has_map": session.map_results is not None,
            "has_multivariate": bool(session.get_mva_registry().all()),
            "num_peaks": session.map_num_peaks,     # of the fit as long as there is no map
            "preview": session.preview and session.preview[1],
        },
    }


class Saved(NamedTuple):
    """What the disk holds of a session, to write only what is different."""
    header: Dict[str, Any]
    marks: Dict[str, Optional[tuple]]


class _Snapshot(NamedTuple):
    """A session at one moment, as it has to be on disk."""
    header: Dict[str, Any]
    marks: Dict[str, Optional[tuple]]
    changed: List[str]              # the parts that are different on disk
    contents: Dict[str, Any]        # of the changed parts, unless the session has none any more


def _snapshot(session) -> Optional[_Snapshot]:
    """None without a dataset: there is nothing to save."""
    with session.lock:
        if session.data is None:
            return None
        marks = _marks(session)
        before = session.saved.marks if session.saved else {}
        changed = [part for part in {**marks, **before} if not _same(before.get(part), marks.get(part))]
        settings = before["ui"][0].get("app") if before.get("ui") else None
        # A look at another page is no change, new limits for the peaks are.
        if any(part != "ui" for part in changed) or session.ui.get("app") != settings:
            session.modified = now_utc()
        preview_of(session)
        header = {**_describe(session), **{name: getattr(session, name) for name in COUNTERS}}
        contents = {part: _content(session, part) if part in PARTS else _result(marks[part][0])
                    for part in changed if marks.get(part) is not None}
        return _Snapshot(header, marks, changed, contents)


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

class WorkspaceStore:
    """The workspaces in one folder, and the thread that saves them.

    Nothing touches the disk before the first list, load or save.
    """

    def __init__(self, root: Path):
        self.root = root
        self._files = threading.RLock()             # one at a time: save, copy, delete
        self._hidden: Set[str] = set()              # being copied right now, or deleted
        self._damaged: Set[str] = set()             # found when they were opened
        self._headers: Dict[str, tuple] = {}        # id -> (which file, header), for the list
        self._usable = False                        # the folder has been written once
        # The queue of the thread: every session once, however many requests it had.
        self._wake = threading.Condition()
        self._waiting: Dict[str, Any] = {}
        self._saving: Optional[Any] = None
        self._thread: Optional[threading.Thread] = None

    def _folder(self, workspace_id: str) -> Path:
        if not is_id(workspace_id):
            raise ValueError("not the id of a workspace")
        return self.root / workspace_id

    def exists(self, workspace_id: str) -> bool:
        if not is_id(workspace_id):
            return False
        folder = self._folder(workspace_id)
        return os.path.isdir(folder) and not os.path.islink(folder)

    # -- saving --------------------------------------------------------------

    def request_save(self, session) -> None:
        """Save a session soon, in the background."""
        with self._wake:
            session.changes += 1
            self._waiting[session.id] = session
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, daemon=True, name="workspaces")
                self._thread.start()
            self._wake.notify_all()

    def _work(self) -> None:
        while True:
            with self._wake:
                self._saving = None
                self._wake.notify_all()             # see flush
                self._wake.wait_for(lambda: self._waiting)
                self._saving = self._waiting.pop(next(iter(self._waiting)))
            self.save(self._saving)

    def flush(self, timeout: float) -> bool:
        """Wait until everything that was asked for is saved."""
        with self._wake:
            return self._wake.wait_for(lambda: not self._waiting and self._saving is None, timeout)

    def save(self, session) -> None:
        """Bring the disk up to date. A failure never stops the user: it is kept for the list
        and the next change tries again."""
        with self._files:
            changes = session.changes
            try:
                if not session.deleted:
                    self._write(session)
            except Exception as exc:  # noqa: BLE001 - the thread must live, the user must know
                session.save_error = f"This analysis could not be saved: {self.explain(exc)}"
                self._usable = False
                logger.warning("workspace %s not saved: %r", session.id, exc,
                               exc_info=not isinstance(exc, OSError))
            else:
                session.save_error, session.saved_changes = None, changes

    def _write(self, session) -> None:
        """Write what is different on disk, if anything."""
        snapshot, saved = _snapshot(session), session.saved
        if saved is not None:
            if snapshot is None or "data" in snapshot.changed:
                self._set_aside(session)
                return self._write(session)
            if not snapshot.changed and all(saved.header.get(name) == value
                                            for name, value in snapshot.header.items()):
                return
            if not all((self._folder(session.id) / name).is_file() for name in saved.header["parts"].values()):
                session.saved = None                # somebody deleted files: write everything again
                return self._write(session)
        if snapshot is not None:
            self._write_snapshot(session, snapshot)

    def _write_snapshot(self, session, snapshot: _Snapshot) -> None:
        folder, saved = self._folder(session.id), session.saved
        folder.mkdir(parents=True, exist_ok=True)
        # Never the name of an existing file, not even of one that an interrupted save left.
        numbers = itertools.count(1 + max((int(found[1]) for found in map(_PART_FILE.fullmatch, os.listdir(folder))
                                           if found), default=0))
        kept = {part: name for part, name in saved.header["parts"].items()
                if part not in snapshot.changed} if saved else {}
        written = {}
        sizes = {name: saved.header["sizes"][name] for name in kept.values()}
        try:
            for part, content in snapshot.contents.items():
                name = f"{part if part in PARTS else 'result'}-{next(numbers)}.npz"
                try:
                    sizes[name] = _write_part(folder / name, content)
                    written[part] = name
                except (TypeError, ValueError):     # a value that no file can hold
                    if part in PARTS:
                        raise
                    logger.warning("result %s of workspace %s cannot be saved", part, session.id, exc_info=True)
            header = {"format": FORMAT, "app": "Nitida", "id": session.id, **snapshot.header,
                      "parts": {**kept, **written}, "sizes": sizes}
            _commit(folder, header)
        except Exception:
            with suppress(OSError):                 # a full disk needs the room
                if (folder / HEADER).exists():
                    _tidy(folder)
                else:                               # the very first save
                    _remove(folder)
            raise
        _sync_folder(folder)
        if saved is None:
            _sync_folder(self.root)
        session.saved = Saved(header, snapshot.marks)
        self._usable = True
        _tidy(folder)

    def _set_aside(self, session) -> None:
        """The session has no dataset any more, or another one. The analysis of the old one becomes
        a workspace of its own: only the user deletes them."""
        folder, header = self._folder(session.id), session.saved.header
        if folder.is_dir():
            _patiently(os.rename, folder, self._folder(str(uuid.uuid4())))
            _sync_folder(self.root)
        with session.lock:
            if session.name == header["name"]:      # else the user gave it another one since
                session.name = None
            session.saved, session.created = None, now_utc()

    def explain(self, error: Exception) -> str:
        """Why something could not be written, in words for the user."""
        code = getattr(error, "errno", None)
        if isinstance(error, MemoryError):
            return "there is not enough memory."
        if code == errno.ENOSPC:
            return "the disk is full."
        if code in (errno.EACCES, errno.EPERM, errno.EROFS):
            return f"Nitida is not allowed to write in {self.root}."
        return f"{getattr(error, 'strerror', None) or error} ({self.root})."

    # -- loading -------------------------------------------------------------

    def load(self, session) -> bool:
        """Fill a new session from the disk. False if there is no such workspace."""
        if not self.exists(session.id):
            return False
        folder = self._folder(session.id)
        header, problem = _read_header(folder)
        if problem is not None:
            raise WorkspaceError(problem)
        try:
            parts = {part: _read_part(folder / name) for part, name in header["parts"].items() if part in PARTS}
            _restore(session, header, parts)
            self._restore_results(session, folder, header)
            session.saved = Saved(header, _marks(session))
            len(session.spectra)                    # builds their index, here in the thread
        except MemoryError:
            raise WorkspaceError(NO_MEMORY) from None
        except PermissionError:
            raise WorkspaceError(NOT_ALLOWED) from None
        except FileNotFoundError:                   # the list sees that by itself
            raise WorkspaceError(FILE_MISSING) from None
        except Exception as exc:  # noqa: BLE001 - a damaged file can raise anything
            logger.warning("workspace %s cannot be read", session.id, exc_info=True)
            if getattr(exc, "errno", None):         # the disk: it may work the next time
                raise WorkspaceError(NOT_READ) from None
            self._damaged.add(session.id)
            raise WorkspaceError(FILE_MISSING) from None
        self._damaged.discard(session.id)
        return True

    @staticmethod
    def _restore_results(session, folder: Path, header: Dict[str, Any]) -> None:
        """The results that can be read. An analysis is opened also when a file of theirs is missing or damaged: a
        method can be run again. The header forgets the file, and the next save deletes it."""
        for part in [part for part in header["parts"] if part not in PARTS]:
            try:
                session.get_mva_registry().add(_model(session, _read_part(folder / header["parts"][part])))
            except Exception as exc:  # noqa: BLE001 - a damaged file can raise anything
                missing = isinstance(exc, FileNotFoundError)
                if isinstance(exc, MemoryError) or getattr(exc, "errno", None) and not missing:
                    raise                           # it may work the next time
                logger.warning("result %s of workspace %s cannot be read: %r", part, session.id, exc)
                del header["parts"][part]

    # -- copies and deletion -------------------------------------------------

    def duplicate(self, workspace_id: str, session=None) -> str:
        """An independent copy on disk. ``session``: the workspace, when it is in memory."""
        copy_id = str(uuid.uuid4())
        source, copy = self._folder(workspace_id), self._folder(copy_id)
        self._hidden.add(copy_id)
        try:
            with self._files:
                if session is not None:
                    self.save(session)
                    if session.save_error:
                        raise WorkspaceError(session.save_error)
                problem = self._entry_on_disk(workspace_id)["error"]
                if problem is not None:
                    raise WorkspaceError(problem)
                header, _ = _read_header(source)
                parts = {part: name for part, name in header["parts"].items()
                         if part in PARTS or (source / name).is_file()}
                copy.mkdir()
                try:
                    for name in parts.values():
                        _copy(source / name, copy / name)
                    now, taken = now_utc(), {entry["name"] for entry in self.entries().values()}
                    _commit(copy, {**header, "parts": parts, "id": copy_id, "created": now, "modified": now,
                                   "name": _name_of_copy(header["name"], taken), "named_by_user": True})
                    _sync_folder(copy)
                    _sync_folder(self.root)
                except Exception:
                    with suppress(OSError):
                        _remove(copy)
                    raise
        finally:
            self._hidden.discard(copy_id)
        return copy_id

    def delete(self, workspace_id: str) -> bool:
        """Delete the folder of a workspace. False if there is none."""
        self._hidden.add(workspace_id)
        try:
            with self._files:                       # the first save may be making the folder just now
                if not self.exists(workspace_id):
                    return False
                _remove(self._folder(workspace_id))
        except Exception:
            self._hidden.discard(workspace_id)
            raise
        self._damaged.discard(workspace_id)
        self._headers.pop(workspace_id, None)
        return True

    # -- the list ------------------------------------------------------------

    def folder_error(self) -> Optional[str]:
        """Why nothing can be saved, or None. Tried once, and again after a failure."""
        if not self._usable:
            # Not with ``tempfile``: on Windows it tries for ever where nobody may write.
            trial = self.root / f"{uuid.uuid4()}.tmp"
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                os.listdir(self.root)
                trial.mkdir()
                trial.rmdir()
            except OSError as exc:
                return f"Your work cannot be saved: {self.explain(exc)}"
            self._usable = True
        return None

    def entries(self) -> Dict[str, Dict[str, Any]]:
        """What the list shows of every workspace on disk. Reads only headers that are new."""
        try:
            names = [item.name for item in os.scandir(self.root) if is_id(item.name)
                     and item.name not in self._hidden and item.is_dir(follow_symlinks=False)]
        except OSError:                             # folder_error says why
            self._usable = False
            return {}
        found = {}
        for workspace_id in names:
            with suppress(FileNotFoundError):       # deleted meanwhile
                entry = self._entry_on_disk(workspace_id)
                if workspace_id not in self._hidden:
                    found[workspace_id] = entry
        return found

    def _entry_on_disk(self, workspace_id: str) -> Dict[str, Any]:
        folder, files, changed = self._folder(workspace_id), {}, 0.0
        try:
            changed = folder.stat().st_mtime
            files = _files_in(folder)
        except FileNotFoundError:                   # deleted meanwhile
            raise
        except OSError:                             # the header will say why
            pass
        info = files.get(HEADER)
        # With the names: a new version has new part files, also in the same tick of the clock.
        stamp = info and (info.st_mtime_ns, info.st_size, sorted(files))
        known, header = self._headers.get(workspace_id, (None, None))
        problem = None
        if header is None or known != stamp:
            header, problem = _read_header(folder)
            if problem is None:                     # the others may be readable the next time
                self._headers[workspace_id] = (stamp, header)
        if problem is None and (workspace_id in self._damaged or any(
                name not in files or files[name].st_size != header["sizes"].get(name)
                for part, name in header["parts"].items() if part in PARTS)):
            problem = FILE_MISSING
        if header is None:
            when = datetime.fromtimestamp(changed, timezone.utc).isoformat(timespec="milliseconds")
            header = {"name": "Unreadable workspace", "named_by_user": False,
                      "created": when, "modified": when, "summary": {}}
        return _entry(workspace_id, header, sum(file.st_size for file in files.values()), error=problem)

    def size(self, workspace_id: str) -> int:
        """Bytes on disk, as far as they can be read."""
        with suppress(OSError):
            return sum(file.st_size for file in _files_in(self._folder(workspace_id)).values())
        return 0


def _name_of_copy(name: str, taken: Set[str]) -> str:
    """"Film (copy)", then "Film (copy 2)", also for a copy of a copy."""
    original = re.sub(r" \(copy(?: \d+)?\)$", "", name)
    numbered = (f"{original} (copy {number})" for number in itertools.count(2))
    return next(copy for copy in itertools.chain([f"{original} (copy)"], numbered) if copy not in taken)


def _entry(workspace_id: str, header: Dict[str, Any], size: int, *, loaded: bool = False,
           job: Optional[Dict[str, Any]] = None, error: Optional[str] = None) -> Dict[str, Any]:
    summary = header["summary"]
    return {
        "id": workspace_id,
        "name": header["name"],
        "named_by_user": header["named_by_user"],
        "file": summary.get("file"),
        "data_mode": summary.get("data_mode"),
        "num_spectra": summary.get("num_spectra", 0),
        "grid": summary.get("grid"),
        "has_background": summary.get("has_background", False),
        "has_crop": summary.get("has_crop", False),
        "has_fit": summary.get("has_fit", False),
        "has_map": summary.get("has_map", False),
        "has_multivariate": summary.get("has_multivariate", False),
        "num_peaks": summary.get("num_peaks", 0),
        "preview": summary.get("preview"),
        "created": header["created"],
        "modified": header["modified"],
        "size": size,
        "loaded": loaded,
        "job": job,
        "error": error,
    }


def entry_of(session, size: int) -> Dict[str, Any]:
    """The entry of a workspace that is in memory, as it is now."""
    with session.lock:
        header, job = _describe(session), session.map_job
        running = {"status": job.status, "progress": job.progress} if session.map_running else None
    return _entry(session.id, header, size, loaded=True, job=running, error=session.save_error)


def overview(manager) -> Dict[str, Any]:
    """Every workspace, on disk or in memory, the one that changed last first."""
    store = manager.store
    if store is None:                   # a shared server must not show the sessions of the others
        return {"enabled": False, "folder": None, "error": None, "total_size": 0, "workspaces": []}
    # The disk first: whatever is opened or saved meanwhile is then taken from memory.
    entries, error = store.entries(), store.folder_error()
    for session in manager.with_dataset():
        size = entries[session.id]["size"] if session.id in entries else 0
        entries[session.id] = entry_of(session, size)
    newest_first = sorted(entries.values(), key=lambda entry: entry["modified"], reverse=True)
    return {
        "enabled": True,
        "folder": str(store.root),
        "error": error,
        "total_size": sum(entry["size"] for entry in newest_first),
        "workspaces": newest_first,
    }
