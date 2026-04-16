"""
In-memory session management for RamanLab Pro.
Replaces Streamlit's st.session_state with a server-side session store.
"""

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
        self.chat_sources: list = []           # [{title, authors, doi, url, pdf_bytes?, text?}]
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

    def touch(self):
        """Update last accessed time."""
        self.last_accessed = time.time()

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


# Global singleton
session_manager = SessionManager()
