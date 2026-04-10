"""
Settings manager module for Raman spectroscopy application.

Provides functions to export, import, validate and apply analysis settings,
as well as built-in presets for common materials (Graphene, Silicon, Diamond).

All functions are decoupled from Streamlit: they accept and return plain
Python dicts instead of reading/writing st.session_state.
"""

from datetime import datetime
from typing import Tuple, Dict, Any


def export_settings_to_json(session_data: dict) -> dict:
    """
    Export current analysis settings to a JSON-serialisable dictionary.
    Captures background subtraction, peak selection, fitting method, and more.

    Args:
        session_data: Dictionary containing the current session state values.
            Expected keys (all optional, with sensible defaults):
                - background_subtracted (bool)
                - background_params (dict)
                - excluded_regions (list)
                - is_cropped (bool)
                - crop_params (dict)
                - fit_method (str)
                - num_peaks (int)
                - literature_peaks (list)
                - filtered_peaks (list)
                - peak_source (str)
                - manual_peak_mode (bool)
                - peak_data_preset (list)
                - use_rigid_constraints (bool)
                - peak_constraints (dict)

    Returns:
        dict: Settings dictionary ready for JSON export.
    """
    settings = {
        "metadata": {
            "export_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "version": "1.1",  # Updated version to support manual peaks
            "app_name": "Raman Spectra Analysis"
        },
        "background_subtraction": {
            "enabled": session_data.get('background_subtracted', False),
            "params": session_data.get('background_params', {}),
            "excluded_regions": session_data.get('excluded_regions', [])
        },
        "spectrum_cropping": {
            "enabled": session_data.get('is_cropped', False),
            "params": session_data.get('crop_params', {})
        },
        "fitting": {
            "method": session_data.get('fit_method', 'curve_fit'),
            "num_peaks": session_data.get('num_peaks', 0)
        },
        "peaks": {
            "literature_peaks": session_data.get('literature_peaks', []),
            "filtered_peaks": session_data.get('filtered_peaks', []),
            "peak_source": session_data.get('peak_source', 'automatic')
        },
        "manual_peaks": {
            "enabled": session_data.get('manual_peak_mode', False),
            "peak_data": session_data.get('peak_data_preset', []),
            "use_rigid_constraints": session_data.get('use_rigid_constraints', False),
            "constraints": session_data.get('peak_constraints', {})
        }
    }

    return settings


def import_settings_from_json(settings_dict: dict) -> Tuple[bool, str, dict]:
    """
    Import and validate settings from a JSON dictionary.

    Validates the required top-level keys and, on success, returns the
    settings dictionary for the caller to store or review before applying.

    Args:
        settings_dict: Dictionary containing settings loaded from JSON.

    Returns:
        tuple: (success: bool, message: str, validated_settings: dict)
            - success: Whether the import was valid.
            - message: Human-readable status message.
            - validated_settings: The original dict (passed through) on success,
              or an empty dict on failure.
    """
    try:
        # Validate structure (flexible for backward compatibility)
        required_keys = ["metadata", "background_subtraction", "fitting", "peaks"]
        for key in required_keys:
            if key not in settings_dict:
                return False, f"Invalid settings file: missing '{key}' section", {}

        return True, "Settings loaded successfully! Review and click 'Apply Settings' to use them.", settings_dict

    except Exception as e:
        return False, f"Error loading settings: {str(e)}", {}


def apply_pending_settings(pending_settings: dict, current_session: dict) -> Tuple[bool, str, dict]:
    """
    Apply pending settings to a session dictionary and return the updated copy.

    Instead of mutating st.session_state directly, this function merges the
    pending settings into a copy of *current_session* and returns it so the
    caller can decide how to persist the values.

    Args:
        pending_settings: The settings dict previously validated by
            :func:`import_settings_from_json`.
        current_session: A dictionary representing the current session state.
            It will **not** be modified in-place; a shallow copy is made first.

    Returns:
        tuple: (success: bool, message: str, updated_session: dict)
            - success: Whether the settings were applied without errors.
            - message: Human-readable status message.
            - updated_session: The session dict with all applicable settings
              merged in.  On failure the original *current_session* is returned
              unchanged.
    """
    if not pending_settings:
        return False, "No settings to apply", current_session

    try:
        settings = pending_settings
        updated = dict(current_session)  # shallow copy

        # Apply background subtraction settings
        if 'background_subtraction' in settings:
            updated['background_subtracted'] = settings['background_subtraction'].get('enabled', False)
            updated['background_params'] = settings['background_subtraction'].get('params', {})
            updated['excluded_regions'] = settings['background_subtraction'].get('excluded_regions', [])

        # Apply spectrum cropping settings (if present)
        if 'spectrum_cropping' in settings:
            updated['is_cropped'] = settings['spectrum_cropping'].get('enabled', False)
            updated['crop_params'] = settings['spectrum_cropping'].get('params', {})

        # Apply fitting settings
        if 'fitting' in settings:
            updated['fit_method'] = settings['fitting'].get('method', 'curve_fit')
            updated['num_peaks'] = settings['fitting'].get('num_peaks', 0)

        # Apply peak settings
        if 'peaks' in settings:
            updated['literature_peaks'] = settings['peaks'].get('literature_peaks', [])
            updated['filtered_peaks'] = settings['peaks'].get('filtered_peaks', [])
            updated['peak_source'] = settings['peaks'].get('peak_source', 'automatic')

        # Apply manual peaks settings (if present - v1.1+)
        if 'manual_peaks' in settings:
            manual_data = settings['manual_peaks']
            updated['manual_peak_mode'] = manual_data.get('enabled', False)
            updated['peak_data_preset'] = manual_data.get('peak_data', [])
            updated['use_rigid_preset'] = manual_data.get('use_rigid_constraints', False)

            # Convert constraints dict keys back to integers if needed
            constraints_raw = manual_data.get('constraints', {})
            if constraints_raw:
                updated['constraints_preset'] = {int(k): v for k, v in constraints_raw.items()}
            else:
                updated['constraints_preset'] = {}

            # Also set num_peaks_preset for the number input
            if updated.get('peak_data_preset'):
                updated['num_peaks_preset'] = len(updated['peak_data_preset'])

        return True, "Settings applied successfully!", updated

    except Exception as e:
        return False, f"Error applying settings: {str(e)}", current_session


def get_built_in_presets() -> dict:
    """
    Return the built-in presets dictionary for common Raman materials.

    Currently provides pre-configured settings for:
        - Graphene (D + G bands)
        - Silicon (520 cm-1)
        - Diamond (1332 cm-1)

    Returns:
        dict: Mapping of preset name to its full settings dictionary.
    """
    built_in_presets = {
        "Graphene (D+G bands)": {
            "metadata": {"preset_type": "built-in", "material": "Graphene"},
            "background_subtraction": {
                "enabled": True,
                "params": {"method": "polynomial", "degree": 3},
                "excluded_regions": []
            },
            "fitting": {"method": "lmfit", "num_peaks": 2},
            "peaks": {
                "filtered_peaks": [
                    {"position": 1350, "assignment": "D band", "height": 1000, "width": 50},
                    {"position": 1580, "assignment": "G band", "height": 1500, "width": 30}
                ],
                "peak_source": "preset"
            }
        },
        "Silicon (520 cm\u207b\u00b9)": {
            "metadata": {"preset_type": "built-in", "material": "Silicon"},
            "background_subtraction": {
                "enabled": True,
                "params": {"method": "polynomial", "degree": 2},
                "excluded_regions": []
            },
            "fitting": {"method": "lmfit", "num_peaks": 1},
            "peaks": {
                "filtered_peaks": [
                    {"position": 520, "assignment": "Si-Si", "height": 2000, "width": 10}
                ],
                "peak_source": "preset"
            }
        },
        "Diamond (1332 cm\u207b\u00b9)": {
            "metadata": {"preset_type": "built-in", "material": "Diamond"},
            "background_subtraction": {
                "enabled": True,
                "params": {"method": "polynomial", "degree": 2},
                "excluded_regions": []
            },
            "fitting": {"method": "lmfit", "num_peaks": 1},
            "peaks": {
                "filtered_peaks": [
                    {"position": 1332, "assignment": "C-C", "height": 3000, "width": 5}
                ],
                "peak_source": "preset"
            }
        }
    }

    return built_in_presets
