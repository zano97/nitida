"""
Session management for Nitida: the state of every analysis that is open.
Replaces Streamlit's st.session_state with a server-side session store.
"""

import builtins
import os
import uuid
import time
import threading
from contextlib import contextmanager, suppress
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from core.preprocess import Preprocessing
from core.spectra import SpectraIndex
from services.map_service import cancel_map
from services.workspaces import WorkspaceError, WorkspaceStore, data_folder, now_utc


class SessionData:
    """Holds all state for a single user session.

    With a ``store`` it is also saved on disk (see ``services/workspaces.py``, which lists
    what is saved: a new attribute that belongs to the analysis must be added there).
    """

    def __init__(self, session_id: Optional[str] = None, store: Optional[WorkspaceStore] = None):
        self.created_at = time.time()
        self.last_accessed = time.time()
        # Held while results that belong together are replaced (see map_service).
        self.lock = threading.RLock()

        # Workspace
        self.id = session_id
        self.store = store
        self.name: Optional[str] = None           # given by the user
        self.created = self.modified = now_utc()
        self.ui: Dict[str, Any] = {}              # what the interface keeps with the analysis
        self.preview: Optional[tuple] = None      # a small picture, see services/preview.py
        self.deleted: bool = False
        self.saved: Optional[Any] = None          # what is on disk, a workspaces.Saved
        self.save_error: Optional[str] = None
        self.changes = self.saved_changes = 0     # requests to save, and how many of them are done
        self._users = 0                           # requests and jobs that are working on it
        self._users_lock = threading.Lock()

        # Data
        self.data: Optional[pd.DataFrame] = None
        self._spectra: Optional[SpectraIndex] = None
        self.data_name: Optional[str] = None      # file name, for titles and reports
        self.data_format: str = "Standard"
        self.data_mode: str = "map"  # "map" | "single" | "collection"
        self.custom_sample_coords: Optional[tuple] = None
        # Vendor-file metadata (laser wavelength, stage positions, …) from
        # io_utils/binary_loader. Kept OUT of self.data so the DataFrame stays
        # strictly numeric (the MVA fingerprint hashes data.values).
        self.data_metadata: Dict[str, Any] = {}

        # Background subtraction
        self.background_params: Dict[str, Any] = {
            'method': 'polynomial',
            'degree': 3,
            'lambda_val': 1e5,
            'ratio': 0.001,
            'iterations': 10,
            'window_size': 50,
            'num_points': 100,
            'smoothing': True,
            'non_negative': False,
        }
        self.background_subtracted: bool = False
        self.excluded_regions: list = []
        self.cosmic_ray_removal: bool = True

        # Fitting
        self.fit_method: str = 'lmfit'
        self.peak_shape: str = 'lorentzian'  # 'lorentzian' | 'gaussian' | 'voigt'
        # The last single-spectrum fit: its popt, how it was obtained (fit_info)
        # and the very spectrum it ran on (a core.preprocess.Processed).
        self.fit_params: Optional[np.ndarray] = None
        self.fit_info: Optional[dict] = None
        self.fit_spectrum: Optional[Any] = None
        self.num_peaks: int = 0

        # Spectrum processing
        self.crop_min: Optional[float] = None
        self.crop_max: Optional[float] = None

        # Map analysis
        self.map_results: Optional[Dict] = None
        self.map_info: Optional[Dict[str, Any]] = None   # how map_results was obtained
        self.map_failed: Dict[int, str] = {}             # pixel number → why it has no result
        self.map_job: Optional[Any] = None               # services.map_service.MapJob

        # What the user asked the assistant, with the answers (see ai/assistant.py)
        self.chat_history: List[dict] = []
        self.removed_answers: List[tuple] = []           # those that were removed last, with their places, for "Undo"
        self.papers_read: List[dict] = []                # about the materials of the answers (see ai/peak_lookup.py)

        # Settings
        self.settings_for_next_file: Optional[dict] = None  # applied before a file was loaded

        # Map results versioning — bumped on every refit / custom parameter
        self.map_results_version: int = 0

        # Pixels refitted by hand: pixel number → {values: what the map had there, failure: why it
        # had none, count: how many refits, and of the last one at_limit, warnings, without_limits}.
        self.refitted_points: Dict[int, dict] = {}

        # Custom parameter expressions → { "ratio_p1_p2": "peak1_amp / peak2_amp", ... }
        # Stored so we can RECOMPUTE them after a refit/revert changes the
        # underlying peak pivots. Without this, the custom pivot becomes stale
        # after a refit: the user sees the same heatmap color because the
        # derived value was computed once and never refreshed.
        self.custom_parameter_expressions: Dict[str, str] = {}

        # Multivariate analysis (see services/mva_service.py). The results are saved, the
        # features can be built again.
        self.mva_version: int = 0                        # goes up when results are dropped: the interface looks at it
        self.mva_changes: Tuple[int, int] = (0, 0)       # how often the spectra changed, and how often the map
        self.mva_feature_matrices: Dict[str, Any] = {}   # number → FeatureMatrix
        self._mva_model_registry: Optional[Any] = None   # the results, see get_mva_registry()
        self.mva_jobs: Dict[str, Dict[str, Any]] = {}    # number → {status, message, error, …}

    def touch(self):
        """Update last accessed time."""
        self.last_accessed = time.time()

    # ------------------------------------------------------------------
    # Workspace
    # ------------------------------------------------------------------

    @property
    def title(self) -> str:
        """The name the user gave, else the one of the file."""
        return self.name or os.path.splitext(self.data_name or "")[0] or "Untitled"

    @property
    def is_blank(self) -> bool:
        """Nothing was ever put in it (the start of the interface makes such sessions)."""
        return self.data is None and not (self.name or self.ui or self.chat_history or self.settings_for_next_file)

    @property
    def numbers(self) -> int:
        """How many numbers its tables keep in memory."""
        tables = [self.data, *(self.map_results or {}).values(),
                  *(matrix.X for matrix in list(self.mva_feature_matrices.values()))]
        return sum(int(np.size(table)) for table in tables if table is not None)

    @contextmanager
    def in_use(self):
        """A request or a map analysis is working on it: it must stay in memory."""
        with self._users_lock:
            self._users += 1
        try:
            yield
        finally:
            with self._users_lock:
                self._users -= 1

    @property
    def can_leave_memory(self) -> bool:
        """Nothing is lost: it is saved as it is, and nobody is working on it."""
        jobs = [job["status"] for job in list(self.mva_jobs.values())]
        return (
            self.saved is not None and self.saved_changes == self.changes
            and not self._users and "running" not in jobs and "pending" not in jobs
            and time.time() - self.last_accessed > 60
        )

    def request_save(self) -> None:
        """Save it in the background, if this server saves sessions at all."""
        if self.store is not None:
            self.store.request_save(self)

    def save_work(self) -> None:
        """Before the dataset is replaced: what is on disk becomes a workspace of its own (see
        ``WorkspaceStore._set_aside``), and the last changes must be part of it."""
        if self.store is not None and self.data is not None:
            self.store.save(self)

    # ------------------------------------------------------------------
    # Spectra
    # ------------------------------------------------------------------

    @property
    def spectra(self) -> Optional[SpectraIndex]:
        """Direct access to the spectra of the loaded dataset, built once per dataset."""
        if self.data is None:
            self._spectra = None
        elif self._spectra is None or self._spectra.source is not self.data:
            self._spectra = SpectraIndex(self.data)
        return self._spectra

    def spectrum_name(self, number: float) -> str:
        """How the file calls a spectrum of a collection; empty if it gives no names."""
        names = self.data_metadata.get("spectrum_names") or []
        return names[int(number)] if 0 <= number < len(names) else ""

    def working_pixel(self) -> Optional[int]:
        """The spectrum every page works on: the one the user picked, else the centre."""
        index = self.spectra
        if index is None:
            return None
        if self.custom_sample_coords:
            return index.nearest(*self.custom_sample_coords)
        return index.centre()

    def working_coords(self) -> Optional[Tuple[float, float]]:
        pixel = self.working_pixel()
        return None if pixel is None else self.spectra.coords(pixel)

    @property
    def map_running(self) -> bool:
        return self.map_job is not None and self.map_job.status == "running"

    @property
    def fitted_shape(self) -> str:
        """Peak shape ``fit_params`` was fitted with. ``peak_shape`` is a setting: it
        can change without a new fit."""
        spec = (self.fit_info or {}).get("spec") or {}
        return spec.get("peak_shape") or self.peak_shape

    @property
    def map_shape(self) -> str:
        """Peak shape of the map results."""
        spec = (self.map_info or {}).get("spec") or {}
        return spec.get("peak_shape") or self.peak_shape

    @property
    def map_num_peaks(self) -> int:
        spec = (self.map_info or {}).get("spec") or {}
        return int(spec.get("num_peaks") or self.num_peaks or 0)

    # ------------------------------------------------------------------
    # Multivariate helpers
    # ------------------------------------------------------------------

    def get_mva_registry(self):
        """The results of the Multivariate page."""
        if self._mva_model_registry is None:
            from core.multivariate.registry import ModelRegistry
            self._mva_model_registry = ModelRegistry()
        return self._mva_model_registry

    def invalidate_mva(self, of_map: bool = False) -> None:
        """The spectra changed, or only the map (``of_map``): drops what the Multivariate page made of them. The
        interface sees the new ``mva_version`` and asks what is left."""
        with self.lock:
            spectra, maps = self.mva_changes
            self.mva_changes = (spectra + (not of_map), maps + 1)
            self.mva_feature_matrices = {number: matrix for number, matrix in self.mva_feature_matrices.items()
                                         if of_map and not matrix.of_map}
            self.get_mva_registry().drop(lambda model: model["of_map"] or not of_map)
            self.mva_version += 1

    def mva_results(self) -> List[str]:
        """The numbers of the results it has, and of those that are being made."""
        with self.lock:
            return [*(model["model_id"] for model in self.get_mva_registry().all()),
                    *(number for number, job in self.mva_jobs.items() if job["status"] == "running")]

    def reset_processing(self) -> None:
        """Clear all derived results — called when a new dataset is loaded.

        Keeps: data, data_format.
        Clears: fit results, map results, cached spectra, the answers of the assistant.
        """
        with self.lock:
            self.fit_params = None
            self.fit_info = None
            self.fit_spectrum = None
            self.num_peaks = 0
            self.background_subtracted = False
            self.excluded_regions = []
            self.cosmic_ray_removal = True      # the page shows it switched on again as well
            self.crop_min = None
            self.crop_max = None
            self.map_results = None
            self.map_info = None
            self.map_failed = {}
            self.map_job = None         # a running analysis sees this and gives up
            self.refitted_points = {}
            self.custom_parameter_expressions = {}
            self.map_results_version += 1     # never back to a number already used as a cache key
            self.chat_history, self.removed_answers = [], []
            self.invalidate_mva()
            self.mva_jobs = {}

    @contextmanager
    def preparing(self):
        """Change how the spectra are prepared. The multivariate results go, unless it comes to the same."""
        with self.lock:
            before = Preprocessing.from_session(self)
            yield
            if Preprocessing.from_session(self) != before:
                self.invalidate_mva()

    def apply_settings(self, state: Dict[str, Any]) -> None:
        """Take the processing of a settings file (``LoadedSettings.session``); what it
        does not mention stays as it is."""
        with self.preparing():
            for name, value in state.items():
                if name == "crop":
                    self.crop_min, self.crop_max = value or (None, None)
                else:
                    setattr(self, name, value)


class SessionManager:
    """Thread-safe session store.

    On a shared development server a session is dropped after ``timeout_seconds``
    without requests. In the desktop app (``timeout_seconds=None``) the only user may
    close the laptop and come back the next day: nothing is dropped for its age.

    With a ``store`` every session with a dataset is a workspace on disk. When those in
    memory hold more than ``max_numbers`` numbers, the least used ones leave it; they come
    back with the next request that asks for them. The one used last always stays.
    """

    def __init__(self, timeout_seconds: Optional[float] = 7200,
                 store: Optional[WorkspaceStore] = None, max_numbers: int = 16_000_000):
        self._sessions: Dict[str, SessionData] = {}
        self._lock = threading.Lock()
        self._timeout = timeout_seconds
        self.store = store
        self._max_numbers = max_numbers
        # Held while a session is read from the disk or deleted: parallel requests read it
        # once, and nobody reads what is being deleted. Taken before ``_lock``.
        self._loading = threading.Lock()
        threading.Thread(target=self._cleanup_loop, daemon=True).start()

    def create_session(self, name: Optional[str] = None) -> str:
        """Create a new session and return its ID."""
        session = SessionData(str(uuid.uuid4()), self.store)
        session.name = name
        with self._lock:
            self._sessions[session.id] = session
        return session.id

    def get_session(self, session_id: str) -> Optional[SessionData]:
        """Get a session by ID, or None if not found/expired. With a store it is read from the
        disk when needed: WorkspaceError if it is there but cannot be read."""
        session = self.in_memory(session_id)
        if session is None and self.store is not None:
            with self._loading:
                session = self.in_memory(session_id) or self._load(session_id)
        return session

    def _load(self, session_id: str) -> Optional[SessionData]:
        session = SessionData(session_id, self.store)
        if not self.store.load(session):
            return None
        session.touch()                 # reading may have taken minutes
        with self._lock:
            self._sessions[session_id] = session
        self.cleanup()                  # it may be one too many for the memory
        return session

    def in_memory(self, session_id: str) -> Optional[SessionData]:
        """Get a session by ID if it is in memory. Never waits for the disk."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if self._timeout is not None and time.time() - session.last_accessed > self._timeout:
                del self._sessions[session_id]
                return None
            session.touch()
            return session

    def get_or_create_session(self, session_id: Optional[str] = None) -> Tuple[str, SessionData]:
        """Get existing session or create new one. Returns (session_id, session)."""
        if session_id:
            with suppress(WorkspaceError):          # the list of workspaces says why
                session = self.get_session(session_id)
                if session is not None:
                    return session_id, session

        new_id = self.create_session()
        return new_id, self._sessions[new_id]

    def with_dataset(self) -> List[SessionData]:
        """The sessions in memory that have a dataset."""
        with self._lock:
            return [session for session in self._sessions.values() if session.data is not None]

    def delete_session(self, session_id: str) -> bool:
        """Delete a session, on disk too. False if there is none."""
        with self._loading:
            with self._lock:
                session = self._sessions.pop(session_id, None)
            if session is not None:
                session.deleted = True          # whatever still works on it is not saved any more
                cancel_map(session)
                session.invalidate_mva()        # a method without its features gives up at its next step
            on_disk = self.store is not None and self.store.delete(session_id)
        return session is not None or on_disk

    def flush(self, timeout: float = 10.0) -> None:
        """Before the program ends: save what is not saved yet, also what failed before. A map
        analysis is stopped: its threads would keep the program running to the last pixel."""
        for session in self.with_dataset():
            cancel_map(session)
            session.request_save()
        if self.store is not None:
            self.store.flush(timeout)

    def cleanup(self) -> None:
        """Drop what nobody is coming back to."""
        with self._lock:
            newest_first = sorted(self._sessions.items(), key=lambda item: -item[1].last_accessed)
            if self.store is not None:
                self._make_room(newest_first)
            elif self._timeout is not None:
                for session_id, session in newest_first:
                    if time.time() - session.last_accessed > self._timeout:
                        del self._sessions[session_id]

    def _make_room(self, newest_first: List[Tuple[str, SessionData]]) -> None:
        """With a store: only what is on disk may leave the memory, and empty sessions."""
        total = sum(session.numbers for _id, session in newest_first)
        # Kept however large it is: the user is looking at it, or comes back to it.
        on_screen = next((session for _id, session in newest_first if session.data is not None), None)
        for session_id, session in reversed(newest_first):
            if session.is_blank:
                if time.time() - session.last_accessed > 7200:
                    del self._sessions[session_id]
            elif total > self._max_numbers and session is not on_screen and session.can_leave_memory:
                del self._sessions[session_id]
                total -= session.numbers

    def _cleanup_loop(self):
        while True:
            time.sleep(60)
            self.cleanup()


# ---- Global singleton (bundle-safe) ----
# Nuitka-compiled apps have a documented failure mode where a module can be
# initialised TWICE — once by the compiled bytecode entry point and once by
# a runtime import path — resulting in two copies of any module-level
# singleton. The symptom for us was: refit writes to SessionManager #1's
# session.map_results, heatmap reads from #2's (stale) copy → pixel never
# updates on screen.
#
# Binding the instance to an attribute of the `builtins` module dodges the
# issue: `builtins` is guaranteed by the language to be unique per
# interpreter, so both copies of `services.session` see the SAME
# SessionManager instance via this lookup.
_SINGLETON_KEY = "_SPECTRA_SESSION_MANAGER_V1"


def get_session_manager():
    """Return THE SessionManager instance, creating it on first call.

    We deliberately do NOT `isinstance(existing, SessionManager)` — under
    Nuitka (or a simple `importlib.reload`) the SAME source file can be
    loaded twice, producing two DISTINCT class objects named
    `SessionManager`. An `isinstance` check against THIS module's class
    would then reject the instance from the FIRST load, defeating the
    whole point.
    Duck-check for the expected method instead: any object that has
    `get_session` + `create_session` + `_sessions` is the same shape and
    is safe to reuse.
    """
    existing = getattr(builtins, _SINGLETON_KEY, None)
    if existing is not None and hasattr(existing, "get_session") and hasattr(existing, "_sessions"):
        return existing
    folder = data_folder()
    mgr = SessionManager(7200) if folder is None else \
        SessionManager(None, store=WorkspaceStore(folder / "workspaces"))
    setattr(builtins, _SINGLETON_KEY, mgr)
    return mgr


# Expose `session_manager` as a module-level name for legacy call-sites that
# do `from services.session import session_manager`. Always resolves to the
# single builtins-bound instance.
session_manager = get_session_manager()
