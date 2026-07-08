"""
In-memory session management for Nitida.
Replaces Streamlit's st.session_state with a server-side session store.
"""

import builtins
import uuid
import time
import threading
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd


class SessionData:
    """Holds all state for a single user session."""

    def __init__(self):
        self.created_at = time.time()
        self.last_accessed = time.time()

        # Data
        self.data: Optional[pd.DataFrame] = None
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
            'lambda_val': 1000,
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
        self.fit_params: Optional[np.ndarray] = None
        self.fit_info: Optional[dict] = None
        self.num_peaks: int = 0
        self.peak_sensitivity: float = 0.05
        self.min_peak_width: int = 3
        self.use_rigid_constraints: bool = False
        self.peak_constraints: Dict = {}
        self.detected_peaks: list = []
        self.selected_peaks: list = []

        # Spectrum processing
        self.subtracted_spectrum: Optional[dict] = None
        self.original_spectrum: Optional[dict] = None
        self.crop_min: Optional[float] = None
        self.crop_max: Optional[float] = None

        # Map analysis
        self.map_results: Optional[Dict] = None
        self.map_job_id: Optional[str] = None
        self.map_progress: float = 0.0
        self.map_running: bool = False

        # AI / Literature (Ollama-based agentic chat)
        self.literature_analysis: Optional[str] = None
        self.literature_peaks: list = []
        self.publications: list = []
        self.chat_history: list = []           # [{role, content, images?}]
        self.chat_sources: list = []           # [{title, authors, doi, url, abstract?}]
        self.model_loaded: bool = False
        self.ai_job_id: Optional[str] = None
        self.ai_progress: float = 0.0
        self.ai_message: str = ""
        self.ai_running: bool = False

        # Settings
        self.pending_settings: Optional[dict] = None

        # Map results versioning — bumped on every refit / custom parameter
        self.map_results_version: int = 0

        # Refit tracking: "x,y" → { peak1_amp, peak1_pos, ..., r_squared, refit_count }
        self.refitted_points: Dict[str, dict] = {}

        # Custom parameter expressions → { "ratio_p1_p2": "peak1_amp / peak2_amp", ... }
        # Stored so we can RECOMPUTE them after a refit/revert changes the
        # underlying peak pivots. Without this, the custom pivot becomes stale
        # after a refit: the user sees the same heatmap color because the
        # derived value was computed once and never refreshed.
        self.custom_parameter_expressions: Dict[str, str] = {}

        # --- Multivariate analysis (new tab) ---
        # Version counter the frontend watches via /api/status to detect
        # upstream-mutation-driven invalidations.
        self.mva_version: int = 0
        # preprocess_signature -> MvaSpectraView (preprocessed spectra on
        # a common grid). LRU-capped.
        self.mva_cache: Dict[str, Any] = {}
        # feature_matrix_sig -> FeatureMatrix
        self.mva_feature_matrices: Dict[str, Any] = {}
        # Registry of model artifacts (scores/loadings/labels/metrics).
        # Allocated lazily in get_mva_registry() to avoid an import cycle.
        self._mva_model_registry: Optional[Any] = None
        # Optional user override for the interpolation grid used by MVA.
        self.mva_common_shifts_hint: Optional[Dict] = None
        # Per-job metadata for async MVA jobs (job_id -> {status, progress,
        # result, error, feature_matrix_sig}).
        self.mva_jobs: Dict[str, Dict[str, Any]] = {}
        self.mva_cache_max_entries: int = 3

    def touch(self):
        """Update last accessed time."""
        self.last_accessed = time.time()

    # ------------------------------------------------------------------
    # Multivariate helpers
    # ------------------------------------------------------------------

    def get_mva_registry(self):
        """Lazy accessor for the per-session MVA model registry."""
        if self._mva_model_registry is None:
            from core.multivariate.registry import ModelRegistry
            self._mva_model_registry = ModelRegistry(max_entries=32)
        return self._mva_model_registry

    def invalidate_mva(self, reason: str = "") -> None:
        """Purge MVA caches whose upstream state is no longer current.

        Called from the existing mutation routes (data load, background,
        crop, cosmic, map refit). Bumps `mva_version` so the frontend can
        notice and clear its own in-memory references.
        """
        # Compute the current preprocess signature so we know which
        # MvaSpectraView entries are still live.
        live_pre_sigs = set()
        try:
            from core.multivariate.feature_builder import _hash  # type: ignore
            payload = {
                "data_fingerprint": self._data_fingerprint(),
                "bg_subtracted": self.background_subtracted,
                "bg_params": self.background_params,
                "excluded_regions": list(self.excluded_regions),
                "cosmic_ray_removal": self.cosmic_ray_removal,
                "crop_min": self.crop_min,
                "crop_max": self.crop_max,
                "common_shifts_hint": self.mva_common_shifts_hint,
            }
            live_pre_sigs.add(_hash(payload))
        except Exception:
            # If anything fails (e.g. no data yet), nuke everything.
            live_pre_sigs = set()

        # Drop stale spectra-views
        self.mva_cache = {
            sig: view for sig, view in self.mva_cache.items() if sig in live_pre_sigs
        }
        # Drop feature matrices whose preprocess signature is gone
        live_fm_sigs = set()
        kept_fms = {}
        for fm_sig, fm in self.mva_feature_matrices.items():
            # Every FeatureMatrix signature is derived from a preprocess_sig;
            # if its parent spectra-view isn't alive, drop it.
            parent = getattr(fm, "_preprocess_signature", None)
            if parent is None or parent in live_pre_sigs:
                kept_fms[fm_sig] = fm
                live_fm_sigs.add(fm_sig)
        self.mva_feature_matrices = kept_fms

        # Drop models whose FM is gone
        if self._mva_model_registry is not None:
            self._mva_model_registry.invalidate_by_feature_matrix(live_fm_sigs)

        self.mva_version += 1

    def _data_fingerprint(self) -> str:
        """Cheap content-hash of the loaded DataFrame."""
        import hashlib
        if self.data is None:
            return "no-data"
        try:
            # Use shape + dtype + a sample of values to avoid hashing big arrays.
            arr = self.data.values
            h = hashlib.sha1()
            h.update(str(arr.shape).encode())
            h.update(str(arr.dtype).encode())
            if arr.size:
                h.update(arr.ravel()[:: max(1, arr.size // 4096)].tobytes())
            return h.hexdigest()
        except Exception:
            return f"df-{id(self.data)}"

    def reset_processing(self) -> None:
        """Clear all derived results — called when a new dataset is loaded.

        Keeps: data, data_format, API keys, pending_settings.
        Clears: fit results, map results, cached spectra, literature results.
        """
        self.fit_params = None
        self.fit_info = None
        self.num_peaks = 0
        self.detected_peaks = []
        self.selected_peaks = []
        self.peak_constraints = {}
        self.subtracted_spectrum = None
        self.original_spectrum = None
        self.background_subtracted = False
        self.excluded_regions = []
        self.crop_min = None
        self.crop_max = None
        self.map_results = None
        self.map_job_id = None
        self.map_progress = 0.0
        self.refitted_points = {}
        self.custom_parameter_expressions = {}
        self.map_running = False
        self.map_results_version = 0
        self.literature_analysis = None
        self.literature_peaks = []
        self.publications = []
        self.chat_history = []
        self.chat_sources = []
        self.model_loaded = False
        self.ai_job_id = None
        self.ai_progress = 0.0
        self.ai_message = ""
        self.ai_running = False
        # MVA reset
        self.mva_version = 0
        self.mva_cache = {}
        self.mva_feature_matrices = {}
        if self._mva_model_registry is not None:
            self._mva_model_registry.clear()
        self.mva_common_shifts_hint = None
        self.mva_jobs = {}

    def apply_dict(self, updated: dict) -> None:
        """Merge a settings-style dict into the session state.

        Keys recognized (all optional):
          background_subtracted, background_params, excluded_regions,
          is_cropped, crop_params, crop_min, crop_max,
          fit_method, num_peaks, literature_peaks, peak_source,
          manual_peak_mode, peak_data_preset, use_rigid_preset,
          constraints_preset, num_peaks_preset.
        """
        if 'background_subtracted' in updated:
            self.background_subtracted = bool(updated['background_subtracted'])
        if 'background_params' in updated and updated['background_params']:
            self.background_params = dict(updated['background_params'])
        if 'excluded_regions' in updated:
            self.excluded_regions = list(updated['excluded_regions'])
        if 'crop_min' in updated:
            self.crop_min = updated['crop_min']
        if 'crop_max' in updated:
            self.crop_max = updated['crop_max']
        # Legacy "crop_params" tuple/list support
        if 'crop_params' in updated and updated['crop_params']:
            crop = updated['crop_params']
            if isinstance(crop, (list, tuple)) and len(crop) == 2:
                self.crop_min, self.crop_max = float(crop[0]), float(crop[1])
            elif isinstance(crop, dict):
                self.crop_min = crop.get('min', self.crop_min)
                self.crop_max = crop.get('max', self.crop_max)
        if 'fit_method' in updated:
            self.fit_method = str(updated['fit_method'])
        if 'peak_shape' in updated:
            self.peak_shape = str(updated['peak_shape'])
        if 'cosmic_ray_removal' in updated:
            self.cosmic_ray_removal = bool(updated['cosmic_ray_removal'])
        if 'num_peaks' in updated:
            self.num_peaks = int(updated['num_peaks'] or 0)
        if 'literature_peaks' in updated:
            self.literature_peaks = list(updated['literature_peaks'])
        if 'use_rigid_preset' in updated:
            self.use_rigid_constraints = bool(updated['use_rigid_preset'])
        if 'constraints_preset' in updated:
            self.peak_constraints = dict(updated['constraints_preset'])

    def to_dict(self) -> dict:
        """Return a serializable summary of the session state."""
        return {
            'has_data': self.data is not None,
            'data_format': self.data_format,
            'data_mode': self.data_mode,
            'background_subtracted': self.background_subtracted,
            'background_method': self.background_params.get('method', 'polynomial'),
            'fit_method': self.fit_method,
            'num_peaks': self.num_peaks,
            'has_fit': self.fit_params is not None,
            'has_map_results': self.map_results is not None,
            'map_running': self.map_running,
            'map_progress': self.map_progress,
            'has_literature': self.literature_analysis is not None,
            'model_loaded': self.model_loaded,
            'excluded_regions': self.excluded_regions,
            'custom_sample_coords': self.custom_sample_coords,
            'mva_version': self.mva_version,
        }


class SessionManager:
    """Thread-safe session store with automatic cleanup."""

    def __init__(self, timeout_seconds: int = 7200):
        self._sessions: Dict[str, SessionData] = {}
        self._lock = threading.Lock()
        self._timeout = timeout_seconds

        # Start cleanup thread
        self._cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._cleanup_thread.start()

    def create_session(self) -> str:
        """Create a new session and return its ID."""
        session_id = str(uuid.uuid4())
        with self._lock:
            self._sessions[session_id] = SessionData()
        return session_id

    def get_session(self, session_id: str) -> Optional[SessionData]:
        """Get a session by ID, or None if not found/expired."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if time.time() - session.last_accessed > self._timeout:
                del self._sessions[session_id]
                return None
            session.touch()
            return session

    def get_or_create_session(self, session_id: Optional[str] = None) -> tuple:
        """Get existing session or create new one. Returns (session_id, session)."""
        if session_id:
            session = self.get_session(session_id)
            if session is not None:
                return session_id, session

        new_id = self.create_session()
        return new_id, self._sessions[new_id]

    def delete_session(self, session_id: str):
        """Delete a session."""
        with self._lock:
            self._sessions.pop(session_id, None)

    def _cleanup_loop(self):
        """Periodically remove expired sessions."""
        while True:
            time.sleep(300)  # Check every 5 minutes
            now = time.time()
            with self._lock:
                expired = [
                    sid for sid, s in self._sessions.items()
                    if now - s.last_accessed > self._timeout
                ]
                for sid in expired:
                    del self._sessions[sid]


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
    mgr = SessionManager()
    setattr(builtins, _SINGLETON_KEY, mgr)
    return mgr


# Expose `session_manager` as a module-level name for legacy call-sites that
# do `from services.session import session_manager`. Always resolves to the
# single builtins-bound instance.
session_manager = get_session_manager()
