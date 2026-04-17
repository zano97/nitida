"""
Agentic chat orchestrator for Raman spectroscopy research assistant.

Uses Ollama (gemma4:e4b) with tool calling to provide an interactive
research assistant that can search literature, read papers, and analyse
the user's spectral data.
"""

import asyncio
import base64
import json
import logging
import re
import time
from io import BytesIO
from typing import Any, AsyncGenerator, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Ollama availability
# ---------------------------------------------------------------------------
try:
    import ollama as _ollama_pkg
    from ollama import AsyncClient as OllamaAsyncClient
    OLLAMA_PKG_AVAILABLE = True
except ImportError:
    _ollama_pkg = None  # type: ignore
    OllamaAsyncClient = None  # type: ignore
    OLLAMA_PKG_AVAILABLE = False

# ---------------------------------------------------------------------------
# Skills (structured workflows for tool usage)
# ---------------------------------------------------------------------------
try:
    from ai.skills import get_relevant_skills
    SKILLS_AVAILABLE = True
except ImportError:
    SKILLS_AVAILABLE = False

    def get_relevant_skills(msg, max_skills=2):
        return []

# ---------------------------------------------------------------------------
# Literature helpers (reused from literature.py)
# ---------------------------------------------------------------------------
try:
    from ai.literature import (
        search_google_scholar,
        download_and_extract_pdf,
        extract_text_from_pdf,
    )
    LITERATURE_AVAILABLE = True
except ImportError:
    LITERATURE_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_NAME = "gemma4:e4b"
OLLAMA_HOST = "http://localhost:11434"
# No artificial cap on tool-call iterations per user message — the agent
# loops until the model stops calling tools. If a request gets stuck, the
# user can interrupt it from the UI.
MAX_PAPER_TEXT_CHARS = 8000   # truncate paper text sent to model
MAX_HISTORY_MESSAGES = 40     # keep conversation manageable

# ---------------------------------------------------------------------------
# Tool definitions (Ollama function-calling format)
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_literature",
            "description": (
                "Search Google Scholar for scientific papers about a topic. "
                "Returns a list of papers with titles, authors, year, DOI and URL. "
                "Use this when the user asks about Raman peaks, material properties, "
                "or anything that requires scientific literature."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query, e.g. 'MoS2 Raman spectroscopy peaks'"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_paper",
            "description": (
                "Download and read a scientific paper given its DOI or URL. "
                "Returns the extracted text content. Use this after search_literature "
                "to read the full content of a promising paper."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doi": {
                        "type": "string",
                        "description": "DOI of the paper (e.g. '10.1021/acs.nanolett.0c01234')"
                    },
                    "url": {
                        "type": "string",
                        "description": "Direct URL to the paper (used as fallback if DOI fails)"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_peaks",
            "description": (
                "Get the user's currently fitted Raman peaks from their analysis. "
                "Returns peak positions (cm^-1), amplitudes, widths, and shape info. "
                "Use this when the user asks about their data or wants to compare "
                "their peaks with literature values."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_analysis_summary",
            "description": (
                "Get a summary of the user's current Raman analysis state: "
                "whether data is loaded, background subtraction method, crop range, "
                "fit quality (R-squared), number of spectra, map analysis status, etc."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_spectrum_image",
            "description": (
                "Get the current fitted spectrum as an image. "
                "Returns a plot showing the experimental data, fitted curve, "
                "and individual peak components. Use this when the user asks "
                "you to look at or analyse their spectrum visually."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "propose_heatmap_parameters",
            "description": (
                "Show the user a list of available heatmap parameters so they can choose "
                "which ones to visualise. ALWAYS call this FIRST before generating any heatmaps. "
                "The user will select the parameters they want, and then you should call "
                "get_heatmap_image for each selected parameter. "
                "NEVER generate heatmaps without first letting the user choose."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_heatmap_image",
            "description": (
                "Get a heatmap image for a SINGLE parameter. "
                "Only call this AFTER the user has selected parameters via propose_heatmap_parameters. "
                "Call once per parameter the user selected. "
                "You MUST set sensible z_min and z_max for the colorbar."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "parameter": {
                        "type": "string",
                        "description": "Parameter to visualise (from the available list)."
                    },
                    "z_min": {
                        "type": "number",
                        "description": "Minimum value for the colorbar."
                    },
                    "z_max": {
                        "type": "number",
                        "description": "Maximum value for the colorbar."
                    },
                    "colorscale": {
                        "type": "string",
                        "description": "Colorscale: 'Viridis', 'Plasma', 'Inferno', 'Hot', 'RdBu', 'RdYlGn'. Default 'Viridis'."
                    }
                },
                "required": ["parameter"]
            }
        }
    },
    # ---------------------------------------------------------------------
    # Multivariate Analysis tools
    # ---------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "list_mva_models",
            "description": (
                "List all multivariate analysis models the user has run in this session: "
                "PCA, NMF, VCA, MCR, UMAP, t-SNE, clustering (K-means, GMM, HDBSCAN, etc.), PLS-DA. "
                "Returns each model's id, method, number of components/clusters, and when it was created. "
                "ALWAYS call this FIRST when the user asks anything about multivariate analysis."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_mva_summary",
            "description": (
                "Get a compact numerical summary of a specific multivariate model. "
                "For PCA: explained variance ratio, cumulative variance, Kaiser/broken-stick component counts. "
                "For NMF/VCA/MCR: reconstruction error, SNR, endmember peak positions. "
                "For clustering: cluster sizes, silhouette, Davies-Bouldin, noise fraction. "
                "For UMAP/t-SNE: embedding bounding box, n_samples. "
                "For PLS-DA: class accuracy, RMSECV, VIP features."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "description": "The model_id returned by list_mva_models.",
                    }
                },
                "required": ["model_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_mva_figures",
            "description": (
                "Show the user a list of available multivariate visualizations so they can choose which ones to render. "
                "ALWAYS call this BEFORE generating any MVA figures. "
                "The user will select which figures to see, and then you should call "
                "get_mva_figure_image for each selected (model_id, view) pair. "
                "NEVER auto-render many figures without this selection step."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_mva_figure_image",
            "description": (
                "Render a specific multivariate figure (e.g. PCA scree, loadings, scores scatter, "
                "cluster spatial map, UMAP embedding) as an image. "
                "Only call this AFTER propose_mva_figures and the user's selection. "
                "One call per figure."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id": {"type": "string", "description": "Model id."},
                    "view": {
                        "type": "string",
                        "description": (
                            "View name. PCA: 'scree'|'loadings'|'scores_scatter'|'spatial_score_map'. "
                            "NMF/VCA/MCR: 'endmembers'|'abundance_map'. "
                            "UMAP/t-SNE: 'embedding'|'spatial_embedding_map'. "
                            "Clustering: 'spatial_map'|'source_scatter'|'centroid_spectra'|'k_sweep'. "
                            "PLS-DA/classifiers: 'rmsecv'|'vip'|'confusion_cv'|'scores'|'permutation'."
                        ),
                    },
                },
                "required": ["model_id", "view"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_feature_matrix_info",
            "description": (
                "Get metadata about the currently built multivariate feature matrix: "
                "feature kind (full spectra / bands / peak params), dimensions, preprocessing settings. "
                "Use this to describe what the MVA models are actually operating on."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

def _execute_search_literature(args: dict, session, progress_cb=None) -> dict:
    """Execute the search_literature tool.

    Searches Google Scholar, then automatically attempts to download and extract
    text from each paper found. Tries open-access sources (Unpaywall, OpenAlex,
    arXiv) first, then Sci-Hub. Emits progress events via `progress_cb`.
    """
    if not LITERATURE_AVAILABLE:
        return {"error": "Literature search libraries not installed (scholarly, requests)."}

    query = args.get("query", "")
    if not query:
        return {"error": "No query provided."}

    def _pg(evt: dict) -> None:
        if progress_cb is not None:
            try:
                progress_cb(evt)
            except Exception:
                pass

    try:
        _pg({"stage": "search", "status": "trying"})
        results = search_google_scholar(query, num_results=5)
        if not results:
            _pg({"stage": "search", "status": "fail", "detail": "no results"})
            return {"papers": [], "message": "No papers found. Try a different query."}
        _pg({"stage": "search", "status": "ok", "detail": f"{len(results)} candidates"})

        summaries = []
        texts_extracted = 0
        import time as _time
        first_download = True

        # Import the new OA-first resolver if available.
        try:
            from ai.literature import resolve_pdf
            _HAS_OA_RESOLVER = True
        except ImportError:
            _HAS_OA_RESOLVER = False

        total = len(results)
        for i, pub in enumerate(results, start=1):
            # Avoid duplicates
            existing_dois = {s.get("doi") for s in session.chat_sources if s.get("doi")}
            existing_titles = {s.get("title", "").lower() for s in session.chat_sources}
            if pub.get("doi") and pub["doi"] in existing_dois:
                continue
            if pub.get("title", "").lower() in existing_titles:
                continue

            # Small polite delay between downloads
            if not first_download:
                _time.sleep(0.5)
            first_download = False

            title = pub.get("title", "Unknown")
            _pg({
                "stage": "download",
                "status": "trying",
                "index": i,
                "total": total,
                "detail": title[:80],
            })

            # Attempt to download PDF and extract text
            extracted_text = ""
            pdf_bytes = None
            try:
                doi = pub.get("doi")
                url = pub.get("url", "")
                if _HAS_OA_RESOLVER:
                    # The resolver still tries everything internally
                    # (cache → Unpaywall → OpenAlex → arXiv → all 6 Sci-Hub
                    # mirrors → direct URL), but we intentionally DO NOT
                    # forward its per-source progress to the UI — a batch of 5
                    # papers × 6 sources produces 30 noisy rows. Users only
                    # care about "did this paper succeed or fail".
                    resolved = resolve_pdf(
                        doi=doi,
                        url=url,
                        title=title,
                        authors=pub.get("authors"),
                        progress_cb=None,
                    )
                    if resolved:
                        pdf_bytes = resolved
                else:
                    # Legacy path
                    if doi:
                        from ai.literature import download_from_scihub
                        pdf_bytes = download_from_scihub(doi)
                if pdf_bytes:
                    extracted_text = extract_text_from_pdf(pdf_bytes)
                elif doi or url:
                    extracted_text = download_and_extract_pdf(url=url, doi=doi)
            except Exception as dl_err:
                logger.warning("Download failed for '%s': %s", pub.get("title", ""), dl_err)
                _pg({
                    "stage": "download", "status": "fail",
                    "index": i, "total": total, "detail": str(dl_err),
                })

            source_entry = {
                "title": pub.get("title", "Unknown"),
                "authors": pub.get("authors", "Unknown"),
                "year": pub.get("year", ""),
                "doi": pub.get("doi"),
                "url": pub.get("url"),
                "pdf_bytes": pdf_bytes,
                "text": extracted_text[:50000] if extracted_text else None,
            }
            session.chat_sources.append(source_entry)

            # Build summary line
            s = f"- {pub.get('title', 'Unknown')}"
            if pub.get("authors"):
                s += f" by {pub['authors']}"
            if pub.get("year"):
                s += f" ({pub['year']})"
            if pub.get("doi"):
                s += f" [DOI: {pub['doi']}]"
            if extracted_text:
                texts_extracted += 1
                _pg({
                    "stage": "download", "status": "ok",
                    "index": i, "total": total,
                    "detail": f"Extracted {len(extracted_text) // 1024} KB",
                })
                # Include a text snippet for the model
                snippet = extracted_text[:2000].replace("\n", " ").strip()
                s += f"\n  TEXT EXCERPT: {snippet}..."
            else:
                _pg({
                    "stage": "download", "status": "fail",
                    "index": i, "total": total,
                    "detail": "No PDF source succeeded",
                })
                s += " [could not download full text]"
            summaries.append(s)

        return {
            "papers_found": len(results),
            "texts_extracted": texts_extracted,
            "papers": "\n".join(summaries),
        }
    except Exception as e:
        logger.error("search_literature failed: %s", e)
        return {"error": f"Search failed: {str(e)}"}


def _execute_read_paper(args: dict, session) -> dict:
    """Execute the read_paper tool."""
    if not LITERATURE_AVAILABLE:
        return {"error": "Literature libraries not installed."}

    doi = args.get("doi", "")
    url = args.get("url", "")

    if not doi and not url:
        return {"error": "Provide either a DOI or URL."}

    try:
        text = download_and_extract_pdf(url=url or "", doi=doi or None)
        if not text or len(text.strip()) < 50:
            return {"error": "Could not download or extract text from the paper."}

        # Store text + PDF in the matching source
        for src in session.chat_sources:
            if (doi and src.get("doi") == doi) or (url and src.get("url") == url):
                src["text"] = text[:50000]
                break
        else:
            # Paper wasn't in sources yet — add it
            session.chat_sources.append({
                "title": f"Paper (DOI: {doi})" if doi else f"Paper ({url[:60]}...)",
                "authors": "",
                "year": "",
                "doi": doi or None,
                "url": url or None,
                "pdf_bytes": None,
                "text": text[:50000],
            })

        truncated = text[:MAX_PAPER_TEXT_CHARS]
        if len(text) > MAX_PAPER_TEXT_CHARS:
            truncated += f"\n\n[... truncated, full text is {len(text)} chars]"

        return {"text": truncated}
    except Exception as e:
        logger.error("read_paper failed: %s", e)
        return {"error": f"Failed to read paper: {str(e)}"}


def _execute_get_current_peaks(args: dict, session) -> dict:
    """Return the user's fitted peaks."""
    if session.fit_params is None:
        return {"message": "No fit has been performed yet. The user needs to fit their spectrum first."}

    num_peaks = session.num_peaks
    params = session.fit_params
    peak_shape = getattr(session, "peak_shape", "lorentzian")

    peaks = []
    for i in range(num_peaks):
        base = i * 4
        if base + 3 < len(params):
            peak = {
                "peak_number": i + 1,
                "amplitude": float(params[base]),
                "position_cm-1": float(params[base + 1]),
                "width": float(params[base + 2]),
                "shape_param": float(params[base + 3]),
            }
            peaks.append(peak)

    info = {}
    if session.fit_info:
        info = {
            "r_squared": session.fit_info.get("r_squared"),
            "reduced_chi_squared": session.fit_info.get("redchi"),
        }

    return {
        "num_peaks": num_peaks,
        "peak_shape": peak_shape,
        "peaks": peaks,
        "fit_quality": info,
    }


def _execute_get_analysis_summary(args: dict, session) -> dict:
    """Return a summary of the current analysis state."""
    summary = {
        "data_loaded": session.data is not None,
        "data_mode": session.data_mode,
    }

    if session.data is not None:
        df = session.data
        summary["num_spectra"] = len(df) if hasattr(df, "__len__") else 0
        # Try to get shift range from columns
        try:
            cols = [c for c in df.columns if c not in ("X", "Y", "x", "y")]
            if cols:
                shifts = [float(c) for c in cols]
                summary["shift_range_cm-1"] = [min(shifts), max(shifts)]
        except (ValueError, AttributeError):
            pass

    summary["background_subtracted"] = session.background_subtracted
    summary["background_method"] = session.background_params.get("method", "none")

    if session.crop_min is not None and session.crop_max is not None:
        summary["crop_range_cm-1"] = [session.crop_min, session.crop_max]

    summary["has_fit"] = session.fit_params is not None
    if session.fit_params is not None:
        summary["num_peaks_fitted"] = session.num_peaks
        summary["peak_shape"] = getattr(session, "peak_shape", "lorentzian")
        if session.fit_info:
            summary["r_squared"] = session.fit_info.get("r_squared")

    summary["has_map_results"] = session.map_results is not None
    if session.map_results is not None:
        summary["map_running"] = session.map_running
        try:
            # map_results is Dict[str, pd.DataFrame] — each key is a parameter,
            # each value is a pivot table (rows=y, columns=x).
            avail_params = [k for k in session.map_results.keys() if k not in ("popt_json",)]
            summary["map_available_parameters"] = avail_params[:20]
            # Count points from first available parameter
            if avail_params:
                first_pivot = session.map_results[avail_params[0]]
                summary["map_grid_size"] = f"{first_pivot.shape[1]}x{first_pivot.shape[0]}"
                summary["map_num_points"] = int(first_pivot.size)
            if "r_squared" in session.map_results:
                import pandas as pd
                r2_pivot = session.map_results["r_squared"]
                r2_vals = r2_pivot.values.flatten()
                r2_vals = r2_vals[~np.isnan(r2_vals)]
                if len(r2_vals) > 0:
                    summary["map_r_squared_mean"] = float(np.mean(r2_vals))
                    summary["map_r_squared_min"] = float(np.min(r2_vals))
        except Exception:
            pass

    return summary


def _generate_fit_plot_png(session) -> Optional[bytes]:
    """Generate a PNG of the fitted spectrum by reusing the viz route internals."""
    if session.fit_params is None or session.num_peaks == 0:
        return None

    try:
        from api.routes_visualization import (
            _get_working_spectrum,
            _build_fit_figure,
        )
        from models.schemas import FitPlotRequest

        raman_shift, intensity = _get_working_spectrum(session, None, None, apply_processing=True)
        popt = np.asarray(session.fit_params, dtype=float)
        peak_shape = getattr(session, "peak_shape", "lorentzian")

        body = FitPlotRequest(
            variant="standard",
            show_components=True,
            show_residuals=True,
        )
        fig = _build_fit_figure(
            raman_shift, intensity, popt, session.num_peaks, body,
            show_residuals=True,
            peak_shape=peak_shape,
        )
        fig.update_layout(width=800, height=500)
        return fig.to_image(format="png", scale=2)
    except Exception as e:
        logger.error("Failed to generate fit plot: %s", e)
        return None


def _generate_heatmap_png(
    session, parameter: str,
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
    colorscale: str = "Viridis",
) -> Optional[bytes]:
    """Generate a PNG heatmap by reusing the viz route internals."""
    if session.map_results is None:
        return None

    if parameter not in session.map_results:
        return None  # caller should report available params

    try:
        from api.routes_visualization import _build_heatmap_figure
        from models.schemas import HeatmapPlotRequest

        body = HeatmapPlotRequest(
            parameter=parameter,
            colorscale=colorscale,
            min_val=z_min,
            max_val=z_max,
            interpolation="None",
            show_grid=False,
            show_values=False,
            high_res=True,
        )

        fig = _build_heatmap_figure(session, body)
        fig.update_layout(width=700, height=600)
        return fig.to_image(format="png", scale=2)
    except Exception as e:
        logger.error("Failed to generate heatmap for '%s': %s", parameter, e)
        return None


def _execute_get_spectrum_image(args: dict, session) -> dict:
    """Generate and return spectrum image as base64."""
    img = _generate_fit_plot_png(session)
    if img is None:
        return {"error": "No fitted spectrum available. The user needs to perform a fit first."}
    return {"image_base64": base64.b64encode(img).decode(), "description": "Fitted Raman spectrum plot"}


def _execute_propose_heatmap_parameters(args: dict, session) -> dict:
    """Return the list of available heatmap parameters with statistics."""
    if session.map_results is None:
        return {"error": "No map results available. Run map analysis first."}

    params_info = []
    for key in session.map_results.keys():
        if key == "popt_json":
            continue
        try:
            pivot = session.map_results[key]
            vals = pivot.values.flatten()
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                continue

            # Friendly label
            label = key
            if key == "r_squared":
                label = "R-squared (fit quality)"
            elif key == "redchi":
                label = "Reduced Chi-squared"
            elif "_pos" in key:
                pn = key.split("_")[0]
                label = f"{pn.capitalize()} Position (cm-1)"
            elif "_amp" in key:
                pn = key.split("_")[0]
                label = f"{pn.capitalize()} Amplitude"
            elif "_fwhm" in key:
                pn = key.split("_")[0]
                label = f"{pn.capitalize()} FWHM (cm-1)"
            elif "_eta" in key:
                pn = key.split("_")[0]
                label = f"{pn.capitalize()} Voigt eta"

            params_info.append({
                "name": key,
                "label": label,
                "median": round(float(np.median(vals)), 2),
                "mean": round(float(np.mean(vals)), 2),
                "p5": round(float(np.percentile(vals, 5)), 2),
                "p95": round(float(np.percentile(vals, 95)), 2),
                "std": round(float(np.std(vals)), 2),
            })
        except Exception:
            params_info.append({"name": key, "label": key})

    if not params_info:
        return {"error": "No plottable parameters found in map results."}

    return {
        "parameters": params_info,
        "message": "The user will now select which parameters to visualise. Wait for their selection.",
        "_propose_params": True,  # Signal for the agent loop to emit special event
    }


def _execute_get_heatmap_image(args: dict, session) -> dict:
    """Generate and return heatmap image as base64.

    If the model omits (or stringly-types) z_min/z_max, we default to the
    P5 / P95 percentiles of the non-NaN values — this gives a colorbar that
    reveals structure instead of being dominated by outliers.
    """
    parameter = args.get("parameter", "r_squared")
    z_min = args.get("z_min")
    z_max = args.get("z_max")
    colorscale = args.get("colorscale", "Viridis")

    # Convert to float if provided
    if z_min is not None:
        try:
            z_min = float(z_min)
        except (ValueError, TypeError):
            z_min = None
    if z_max is not None:
        try:
            z_max = float(z_max)
        except (ValueError, TypeError):
            z_max = None

    # Backend default: if the model didn't set one of the bounds, use P5/P95
    # of the parameter. This replicates the old "prima era meglio" behavior
    # where colorbars were always well-ranged.
    if (z_min is None or z_max is None) and session.map_results is not None:
        pivot = session.map_results.get(parameter)
        if pivot is not None:
            try:
                vals = pivot.values.flatten()
                vals = vals[~np.isnan(vals)]
                if vals.size >= 2:
                    if z_min is None:
                        z_min = float(np.percentile(vals, 5))
                    if z_max is None:
                        z_max = float(np.percentile(vals, 95))
                    # Guard against P5 == P95 (constant map): widen slightly
                    if z_max <= z_min:
                        z_max = z_min + max(abs(z_min) * 1e-3, 1e-6)
            except Exception:
                pass

    img = _generate_heatmap_png(session, parameter, z_min=z_min, z_max=z_max, colorscale=colorscale)
    if img is None:
        # List available parameters to help the model
        if session.map_results:
            avail = [k for k in session.map_results.keys() if k != "popt_json"]
            return {"error": f"Parameter '{parameter}' not found. Available: {', '.join(avail)}"}
        return {"error": "No map results available. Run map analysis first."}
    return {"image_base64": base64.b64encode(img).decode(), "description": f"Heatmap: {parameter}"}


# ---------------------------------------------------------------------------
# Multivariate Analysis executors
# ---------------------------------------------------------------------------

# Map method → list of view names the /figure endpoint supports (mirrors the
# dispatcher at backend/api/routes_mva.py:get_figure).
_MVA_VIEWS_BY_METHOD: Dict[str, List[str]] = {
    "pca": ["scree", "loadings", "scores_scatter", "scores_scatter_3d", "spatial_score_map"],
    "nmf": ["endmembers", "abundance_map"],
    "vca": ["endmembers", "abundance_map"],
    "mcr": ["endmembers", "abundance_map"],
    "mcr_als": ["endmembers", "abundance_map"],
    "umap": ["embedding", "embedding_3d", "spatial_embedding_map"],
    "tsne": ["embedding", "embedding_3d", "spatial_embedding_map"],
    "cluster_kmeans": ["spatial_map", "source_scatter", "centroid_spectra", "k_sweep"],
    "cluster_gmm": ["spatial_map", "source_scatter", "centroid_spectra", "k_sweep"],
    "cluster_agglomerative": ["spatial_map", "source_scatter", "centroid_spectra", "k_sweep"],
    "cluster_hdbscan": ["spatial_map", "source_scatter", "centroid_spectra"],
    "cluster_spectral": ["spatial_map", "source_scatter", "centroid_spectra"],
    "plsda": ["rmsecv", "vip", "confusion_train", "confusion_cv", "scores", "permutation"],
    "svm": ["confusion_cv", "permutation"],
    "random_forest": ["confusion_cv", "vip", "permutation"],
    "logistic_regression": ["confusion_cv", "permutation"],
    "knn": ["confusion_cv", "permutation"],
    "gradient_boosting": ["confusion_cv", "vip", "permutation"],
}


def _pretty_method(method: str) -> str:
    labels = {
        "pca": "PCA",
        "nmf": "NMF",
        "vca": "VCA",
        "mcr": "MCR-ALS",
        "mcr_als": "MCR-ALS",
        "umap": "UMAP",
        "tsne": "t-SNE",
        "plsda": "PLS-DA",
        "cluster_kmeans": "K-Means",
        "cluster_gmm": "GMM",
        "cluster_agglomerative": "Agglomerative",
        "cluster_hdbscan": "HDBSCAN",
        "cluster_spectral": "Spectral Clustering",
    }
    return labels.get(method, method)


def _execute_list_mva_models(args: dict, session) -> dict:
    """List all MVA models the user has run in this session."""
    try:
        registry = session.get_mva_registry()
    except Exception as e:
        return {"error": f"MVA registry unavailable: {e}"}

    entries = registry.list()
    if not entries:
        return {
            "models": [],
            "message": "No multivariate models have been run yet. Tell the user to open the Multivariate page and run PCA, clustering, UMAP, etc. first.",
        }

    models_out = []
    for e in entries:
        full = registry.get(e["model_id"]) or {}
        art = full.get("artifact", {}) or {}
        method = e.get("method", "?")
        summary: Dict[str, Any] = {
            "model_id": e["model_id"],
            "method": method,
            "method_label": _pretty_method(method),
            "created_at": e.get("created_at"),
        }
        # Compact per-method hints
        if method == "pca":
            evr = art.get("explained_variance_ratio")
            if evr is not None:
                summary["n_components"] = int(len(evr))
        elif method.startswith("cluster_"):
            labels = art.get("labels")
            if labels is not None:
                lbls = np.asarray(labels)
                uniq = [int(x) for x in np.unique(lbls) if int(x) >= 0]
                summary["n_clusters"] = len(uniq)
        elif method in {"umap", "tsne"}:
            emb = art.get("embedding")
            if emb is not None:
                summary["n_samples"] = int(np.asarray(emb).shape[0])
        elif method in {"nmf", "vca", "mcr", "mcr_als"}:
            summary["n_components"] = int(art.get("n_components") or 0)
        models_out.append(summary)

    return {"models": models_out, "count": len(models_out)}


def _execute_get_mva_summary(args: dict, session) -> dict:
    """Produce a compact numerical+text summary of one MVA model."""
    model_id = args.get("model_id")
    if not model_id:
        return {"error": "model_id is required."}

    try:
        registry = session.get_mva_registry()
    except Exception as e:
        return {"error": f"MVA registry unavailable: {e}"}

    entry = registry.get(model_id)
    if entry is None:
        return {"error": f"Model '{model_id}' not found. Call list_mva_models to see available ids."}

    method = entry.get("method", "?")
    art = entry.get("artifact", {}) or {}
    out: Dict[str, Any] = {"model_id": model_id, "method": method, "method_label": _pretty_method(method)}

    try:
        if method == "pca":
            evr = np.asarray(art.get("explained_variance_ratio", []), dtype=float)
            cumevr = np.asarray(art.get("cumulative_evr", np.cumsum(evr) if evr.size else []), dtype=float)
            out["n_components"] = int(evr.size)
            out["explained_variance_ratio"] = [round(float(v), 4) for v in evr[:10]]
            out["cumulative_explained_variance"] = [round(float(v), 4) for v in cumevr[:10]]
            if art.get("kaiser_k") is not None:
                out["kaiser_k"] = int(art["kaiser_k"])
            if art.get("broken_stick_k") is not None:
                out["broken_stick_k"] = int(art["broken_stick_k"])
            # Top-loading features for each PC (first 5 PCs). Label the units
            # so the model writes "at 1350 cm^-1" instead of "peak1_fwhm".
            loadings = art.get("loadings")
            fax = art.get("feature_axis")
            feature_kind = art.get("feature_kind", "unknown")
            if loadings is not None and fax is not None:
                L = np.asarray(loadings)
                ax = np.asarray(fax)
                top_by_pc: List[Dict[str, Any]] = []
                for pc in range(min(5, L.shape[1])):
                    col = np.abs(L[:, pc])
                    idx = np.argsort(col)[-5:][::-1]
                    top = []
                    for i in idx:
                        raw = ax[i]
                        try:
                            val = float(raw)
                            if feature_kind == "shift":
                                feat_label = f"{val:.1f} cm^-1"
                            elif feature_kind == "band":
                                feat_label = f"band center {val:.1f} cm^-1"
                            else:
                                feat_label = f"{val:.3f}"
                        except Exception:
                            feat_label = str(raw)
                        top.append({"feature": feat_label, "loading": round(float(L[i, pc]), 4)})
                    top_by_pc.append({"pc": pc + 1, "top_features": top})
                out["top_loadings_per_pc"] = top_by_pc
        elif method in {"nmf", "vca", "mcr", "mcr_als"}:
            out["n_components"] = int(art.get("n_components") or 0)
            if art.get("reconstruction_error") is not None:
                out["reconstruction_error"] = round(float(art["reconstruction_error"]), 6)
            if art.get("snr_db") is not None:
                out["snr_db"] = round(float(art["snr_db"]), 2)
            if art.get("lof_percent") is not None:
                out["lack_of_fit_percent"] = round(float(art["lof_percent"]), 3)
            H = art.get("H") if "H" in art else art.get("endmembers")
            fax = art.get("feature_axis")
            feature_kind = art.get("feature_kind", "unknown")
            if H is not None and fax is not None:
                Harr = np.asarray(H)
                ax = np.asarray(fax)
                peaks_per_comp: List[Dict[str, Any]] = []
                for c in range(Harr.shape[0]):
                    row = Harr[c]
                    idx = np.argsort(row)[-5:][::-1]
                    top = []
                    for i in idx:
                        raw = ax[i]
                        try:
                            val = float(raw)
                            feat_label = (
                                f"{val:.1f} cm^-1" if feature_kind in ("shift", "band")
                                else f"{val:.3f}"
                            )
                        except Exception:
                            feat_label = str(raw)
                        top.append({"feature": feat_label, "intensity": round(float(row[i]), 4)})
                    peaks_per_comp.append({"component": c + 1, "top_peaks": top})
                out["top_peaks_per_endmember"] = peaks_per_comp
        elif method in {"umap", "tsne"}:
            emb = np.asarray(art.get("embedding", []))
            if emb.size:
                out["n_samples"] = int(emb.shape[0])
                out["n_dimensions"] = int(emb.shape[1])
                out["bounding_box"] = {
                    "min": [round(float(emb[:, d].min()), 3) for d in range(emb.shape[1])],
                    "max": [round(float(emb[:, d].max()), 3) for d in range(emb.shape[1])],
                }
        elif method.startswith("cluster_"):
            labels = np.asarray(art.get("labels", []))
            if labels.size:
                uniq, counts = np.unique(labels, return_counts=True)
                sizes = {int(u): int(c) for u, c in zip(uniq, counts)}
                n_noise = sizes.pop(-1, 0)
                out["n_clusters"] = len(sizes)
                out["cluster_sizes"] = sizes
                if n_noise:
                    out["noise_points"] = n_noise
                    out["noise_fraction"] = round(n_noise / labels.size, 4)
            metrics = art.get("metrics") or {}
            for key in ("silhouette", "davies_bouldin", "calinski_harabasz", "inertia"):
                if key in metrics and metrics[key] is not None:
                    try:
                        out[key] = round(float(metrics[key]), 4)
                    except Exception:
                        out[key] = metrics[key]
        elif method in {"plsda", "svm", "random_forest", "logistic_regression", "knn", "gradient_boosting"}:
            if "classes" in art:
                out["classes"] = list(art["classes"])
            if art.get("n_components") is not None:
                out["n_components"] = int(art["n_components"])
            rmsecv = art.get("rmsecv_per_k")
            if rmsecv is not None:
                out["rmsecv_per_k"] = [round(float(v), 4) for v in np.asarray(rmsecv)[:10]]
            confusion = art.get("confusion_cv")
            if confusion is not None:
                carr = np.asarray(confusion)
                if carr.ndim == 2 and carr.shape[0] == carr.shape[1]:
                    diag_acc = float(np.trace(carr)) / max(float(carr.sum()), 1.0)
                    out["cv_accuracy"] = round(diag_acc, 4)
            vip = art.get("vip_scores") or art.get("feature_importance")
            fax = art.get("feature_axis")
            if vip is not None and fax is not None:
                v = np.asarray(vip).astype(float)
                ax = np.asarray(fax)
                idx = np.argsort(v)[-10:][::-1]
                top_vip = []
                for i in idx:
                    pos = ax[i]
                    try:
                        pos = float(pos)
                    except Exception:
                        pos = str(pos)
                    top_vip.append({"feature": pos, "importance": round(float(v[i]), 4)})
                out["top_important_features"] = top_vip
    except Exception as e:
        out["warning"] = f"Partial summary due to: {e}"

    # Feature-matrix context for THIS model (not the session's global list —
    # the model MUST use these fields, never the output of
    # get_feature_matrix_info, to describe what was analyzed).
    kind = art.get("feature_kind", "unknown")
    out["feature_kind"] = kind
    # Plain-English description so the model can't misrepresent it in prose
    if kind == "shift":
        out["feature_kind_description"] = (
            "FULL RAMAN SPECTRA — each feature is a wavenumber (cm^-1), not a fitted parameter. "
            "Do NOT describe this model as 'performed on peak parameters'."
        )
    elif kind == "band":
        out["feature_kind_description"] = (
            "SPECTRAL BANDS — each feature is an integrated intensity over a wavenumber range."
        )
    elif kind == "param":
        out["feature_kind_description"] = (
            "FITTED PEAK PARAMETERS — each feature is a fitted parameter (peak_pos, peak_amp, peak_fwhm, etc.)."
        )
    else:
        out["feature_kind_description"] = f"feature_kind={kind}"

    fax = art.get("feature_axis")
    if fax is not None:
        try:
            fax_arr = np.asarray(fax)
            numeric = all(isinstance(x, (int, float, np.number)) for x in fax_arr[:5])
            if numeric:
                out["feature_axis_span_cm-1"] = [
                    round(float(np.min(fax_arr)), 2),
                    round(float(np.max(fax_arr)), 2),
                ]
                out["n_features"] = int(fax_arr.size)
                # Clear hint that these are wavenumbers
                out["feature_axis_unit"] = "cm^-1"
            else:
                # String feature names (peak_params case)
                out["feature_axis_names"] = [str(x) for x in fax_arr.tolist()]
                out["n_features"] = int(fax_arr.size)
        except Exception:
            pass

    return out


def _execute_propose_mva_figures(args: dict, session) -> dict:
    """Enumerate all active MVA models and their available views."""
    try:
        registry = session.get_mva_registry()
    except Exception as e:
        return {"error": f"MVA registry unavailable: {e}"}

    entries = registry.list()
    if not entries:
        return {
            "error": "No multivariate models available. Tell the user to run one from the Multivariate page first.",
        }

    figures: List[Dict[str, Any]] = []
    for e in entries:
        method = e.get("method", "?")
        model_id = e["model_id"]
        label_prefix = _pretty_method(method)
        views = _MVA_VIEWS_BY_METHOD.get(method, [])
        for v in views:
            figures.append({
                "model_id": model_id,
                "method": method,
                "view": v,
                "label": f"{label_prefix} — {v.replace('_', ' ')}",
                # Composite name the selector will send back so the model can
                # parse it without juggling two fields.
                "name": f"{model_id}::{v}",
            })

    if not figures:
        return {"error": "No figures available for the current MVA models."}

    return {
        "figures": figures,
        "message": "The user will now select which MVA figures to render. Wait for their selection.",
        "_propose_mva_figures": True,  # Signal for the agent loop
    }


def _render_mva_figure_png(
    session, model_id: str, view: str,
    width: int = 900, height: int = 560, scale: int = 2,
) -> Optional[bytes]:
    """Render an MVA figure as PNG bytes by calling the same figure builders
    the /figure endpoint uses. Returns None on failure.
    """
    try:
        # Lazy import to avoid a circular import at module load time.
        from api.routes_mva import (
            _pca_figure, _nmf_figure, _endmember_figure,
            _embedding_figure, _cluster_figure, _plsda_figure,
            _backfill_artifact_xy,
        )
    except Exception as e:
        logger.error("Could not import MVA figure builders: %s", e)
        return None

    try:
        registry = session.get_mva_registry()
        entry = registry.get(model_id)
        if entry is None:
            return None
        artifact = _backfill_artifact_xy(session, entry["artifact"])
        method = entry["method"]

        fig = None
        if method == "pca":
            fig = _pca_figure(artifact, view)
        elif method == "nmf":
            fig = _nmf_figure(artifact, view)
        elif method in {"vca", "mcr", "mcr_als"}:
            fig = _endmember_figure(artifact, view)
        elif method in {"umap", "tsne"}:
            fig = _embedding_figure(artifact, view)
        elif method.startswith("cluster_"):
            fig = _cluster_figure(artifact, view, method)
        elif method in {"plsda", "svm", "random_forest", "logistic_regression", "knn", "gradient_boosting"}:
            fig = _plsda_figure(artifact, view)

        if fig is None:
            return None

        fig.update_layout(width=width, height=height)
        return fig.to_image(format="png", scale=scale)
    except Exception as e:
        logger.error("Failed to render MVA figure %s/%s: %s", model_id, view, e)
        return None


def _execute_get_mva_figure_image(args: dict, session) -> dict:
    """Render an MVA figure and return base64 PNG."""
    model_id = args.get("model_id", "")
    view = args.get("view", "")
    if not model_id or not view:
        return {"error": "Both model_id and view are required."}

    img = _render_mva_figure_png(session, model_id, view)
    if img is None:
        return {
            "error": (
                f"Could not render view '{view}' for model '{model_id}'. "
                f"Either the model_id is wrong, the view is not supported for this method, "
                f"or the figure render failed (kaleido missing?)."
            )
        }

    # Build a friendly description using method metadata
    try:
        entry = session.get_mva_registry().get(model_id)
        method = entry.get("method", "?") if entry else "?"
        desc = f"{_pretty_method(method)} — {view.replace('_', ' ')}"
    except Exception:
        desc = f"{view}"

    return {
        "image_base64": base64.b64encode(img).decode(),
        "description": desc,
    }


def _execute_get_feature_matrix_info(args: dict, session) -> dict:
    """Return metadata about the currently built MVA feature matrices."""
    fms = getattr(session, "mva_feature_matrices", {}) or {}
    if not fms:
        return {"message": "No feature matrix has been built yet."}

    entries = []
    for sig, fm in fms.items():
        info: Dict[str, Any] = {"feature_matrix_sig": sig[:12] + "…"}
        for attr, key in [
            ("feature_kind", "feature_kind"),
            ("n_rows", "n_rows"),
            ("n_cols", "n_cols"),
            ("n_nan_rows", "n_nan_rows"),
        ]:
            if hasattr(fm, attr):
                try:
                    info[key] = getattr(fm, attr)
                except Exception:
                    pass
        try:
            fax = getattr(fm, "feature_axis", None)
            if fax is not None:
                fax_arr = np.asarray(fax)
                if fax_arr.size and all(isinstance(x, (int, float, np.number)) for x in fax_arr[:5]):
                    info["feature_axis_span"] = [
                        round(float(np.min(fax_arr)), 2),
                        round(float(np.max(fax_arr)), 2),
                    ]
        except Exception:
            pass
        try:
            pre = getattr(fm, "preprocessing", None)
            if pre:
                info["preprocessing"] = pre
        except Exception:
            pass
        entries.append(info)

    return {"feature_matrices": entries, "count": len(entries)}


# Tool dispatcher
TOOL_EXECUTORS = {
    "search_literature": _execute_search_literature,
    "read_paper": _execute_read_paper,
    "get_current_peaks": _execute_get_current_peaks,
    "get_analysis_summary": _execute_get_analysis_summary,
    "get_spectrum_image": _execute_get_spectrum_image,
    "propose_heatmap_parameters": _execute_propose_heatmap_parameters,
    "get_heatmap_image": _execute_get_heatmap_image,
    # MVA tools
    "list_mva_models": _execute_list_mva_models,
    "get_mva_summary": _execute_get_mva_summary,
    "propose_mva_figures": _execute_propose_mva_figures,
    "get_mva_figure_image": _execute_get_mva_figure_image,
    "get_feature_matrix_info": _execute_get_feature_matrix_info,
}


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

def _build_system_prompt(session) -> str:
    """Build a context-aware system prompt."""
    material = getattr(session, "_material_name", "") or "not specified"

    context_lines = [f"- Material under study: {material}"]

    if session.data is not None:
        context_lines.append(f"- Data loaded: Yes ({session.data_mode} mode)")
        try:
            cols = [c for c in session.data.columns if c not in ("X", "Y", "x", "y")]
            if cols:
                shifts = [float(c) for c in cols]
                context_lines.append(f"- Raman shift range: {min(shifts):.0f} - {max(shifts):.0f} cm^-1")
                context_lines.append(f"- Number of spectra: {len(session.data)}")
        except (ValueError, AttributeError):
            pass
    else:
        context_lines.append("- Data loaded: No")

    context_lines.append(f"- Background subtracted: {'Yes' if session.background_subtracted else 'No'}")

    if session.fit_params is not None:
        context_lines.append(f"- Fit performed: Yes ({session.num_peaks} peaks, {getattr(session, 'peak_shape', 'lorentzian')})")
        if session.fit_info:
            r2 = session.fit_info.get("r_squared")
            if r2 is not None:
                context_lines.append(f"- Fit R-squared: {r2:.4f}")
        # List peak positions
        positions = []
        for i in range(session.num_peaks):
            idx = i * 4 + 1
            if idx < len(session.fit_params):
                positions.append(f"{session.fit_params[idx]:.1f}")
        if positions:
            context_lines.append(f"- Fitted peak positions (cm^-1): {', '.join(positions)}")
    else:
        context_lines.append("- Fit performed: No")

    if session.map_results is not None:
        context_lines.append("- Map analysis: Available")
    else:
        context_lines.append("- Map analysis: Not performed")

    # Multivariate analysis state
    try:
        registry = session.get_mva_registry() if hasattr(session, "get_mva_registry") else None
        mva_entries = registry.list() if registry else []
    except Exception:
        mva_entries = []
    if mva_entries:
        methods = sorted({e.get("method", "?") for e in mva_entries})
        context_lines.append(
            f"- Multivariate analysis: {len(mva_entries)} model(s) available ({', '.join(methods)})"
        )
    else:
        context_lines.append("- Multivariate analysis: No models run yet")

    # Feature matrix (if any)
    try:
        n_fms = len(getattr(session, "mva_feature_matrices", {}) or {})
    except Exception:
        n_fms = 0
    if n_fms:
        context_lines.append(f"- MVA feature matrices built: {n_fms}")

    context_block = "\n".join(context_lines)

    # Build list of available heatmap parameters
    heatmap_params_hint = ""
    if session.map_results is not None:
        avail = [k for k in session.map_results.keys() if k != "popt_json"]
        if avail:
            heatmap_params_hint = f"\nAvailable heatmap parameters: {', '.join(avail)}"

    return f"""You are a Raman spectroscopy research assistant integrated into RamanLab Pro.

Current analysis context:
{context_block}{heatmap_params_hint}

## Your capabilities
You have tools to: search scientific literature (Google Scholar + auto-download via Sci-Hub), read your user's fitted peaks, view their spectrum and heatmaps, and get an analysis summary.

## Rules for using tools

### Images — ONLY when data is available
- Look at the context above. If "Fit performed: No", do NOT call get_spectrum_image — it will fail with "No fitted spectrum available". In that case, answer from literature alone.
- If "Fit performed: Yes" AND the user is asking about their data, call get_spectrum_image.
- If "Map analysis: Available", you can call propose_heatmap_parameters to let the user choose maps.
- If "Map analysis: Not performed", NEVER call propose_heatmap_parameters or get_heatmap_image — they will fail.
- CRITICAL: When generating heatmaps, use the P5/P95 values you receive — P5 as z_min, P95 as z_max. Never use raw min/max.

### Handling missing data
- NEVER refuse to answer just because the user hasn't fitted yet. Always deliver the requested literature research / explanation first.
- If a tool returns "No fitted spectrum available" or similar, ACKNOWLEDGE briefly and continue with what you can do from literature.
- Do NOT write things like "please fit first, I'll wait". Just answer what the user asked, using literature data.

### Literature search
- When searching, the tool automatically tries open-access sources first (Unpaywall, OpenAlex, arXiv), then Sci-Hub as fallback
- You'll receive text excerpts directly — use them to cite specific findings
- Always cite: author, year, and specific wavenumber values mentioned
- After searching, provide a detailed analysis comparing literature values with the user's peaks

### Multivariate Analysis (PCA/NMF/UMAP/t-SNE/clustering/PLS-DA)
MANDATORY WORKFLOW — do NOT deviate, do NOT render figures on your own:

1. ALWAYS call `list_mva_models` FIRST. If empty, tell the user to run a model on the Multivariate page and STOP — never fabricate MVA results.
2. For each relevant model, call `get_mva_summary` with its model_id for numerical context.
3. BEFORE rendering ANY MVA figure, you MUST call `propose_mva_figures`. This opens a picker dialog; the user selects which figures they want. You CANNOT choose the figures yourself — the user chooses.
4. The agent loop will PAUSE after `propose_mva_figures`. The user's selection arrives as a follow-up message listing specific (model_id, view) pairs. Only then call `get_mva_figure_image` for each one.
5. NEVER call `get_mva_figure_image` before step 3 and the user's selection. If you do, the figures shown are wrong and the user will be frustrated.
6. The images returned by `get_mva_figure_image` ARE passed to you as vision input — look at them carefully and incorporate what you see (cluster shapes, loading peaks, spatial patterns) into your written interpretation.
7. After all chosen figures are rendered, write an interpretation covering: variance explained, loading peaks vs. known vibrational modes, spatial heterogeneity in abundance/cluster maps, silhouette/Davies-Bouldin for cluster quality.

### CRITICAL — feature-kind attribution
- To describe WHAT a model was run on (full spectra vs. peak parameters vs. bands), read the `feature_kind_description` field from `get_mva_summary(model_id)`. This is the authoritative source for THAT specific model.
- NEVER describe a model using the output of `get_feature_matrix_info` — that tool lists ALL feature matrices the session has ever built, including old ones from earlier analyses. Mixing them up causes wrong statements like "PCA was run on peak parameters" when it was actually run on the full spectrum.
- If the PCA's `feature_kind` is "shift", say "run on the full Raman spectra" and refer to loading peaks by wavenumber (cm^-1), not by peak_param names.

### Response format
- Use markdown: **bold**, bullet lists, ## headers, tables
- For wavenumber values, write them as plain text like "1347 cm-1" (avoid complex LaTeX)
- Structure responses with clear sections
- Be specific: don't just list peaks, explain what each peak means physically
- When comparing with literature, note if the user's values match, shift, or deviate
"""


# ---------------------------------------------------------------------------
# Ollama status helpers
# ---------------------------------------------------------------------------

def check_ollama_running() -> bool:
    """Check if the Ollama server is reachable."""
    try:
        import requests
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def check_model_available() -> bool:
    """Check if the target model is pulled."""
    try:
        import requests
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=3)
        if r.status_code != 200:
            return False
        models = r.json().get("models", [])
        for m in models:
            name = m.get("name", "")
            # Match "gemma4:e4b" or "gemma4:e4b" with tag variants
            if name == MODEL_NAME or name.startswith(MODEL_NAME.split(":")[0] + ":"):
                if MODEL_NAME.split(":")[1] in name:
                    return True
        return False
    except Exception:
        return False


async def pull_model_stream() -> AsyncGenerator[dict, None]:
    """Pull the model with progress updates."""
    if not OLLAMA_PKG_AVAILABLE:
        yield {"error": "ollama Python package not installed"}
        return

    try:
        import requests
        import json as _json

        resp = requests.post(
            f"{OLLAMA_HOST}/api/pull",
            json={"name": MODEL_NAME},
            stream=True,
            timeout=600,
        )

        for line in resp.iter_lines():
            if line:
                try:
                    data = _json.loads(line)
                    status = data.get("status", "")
                    total = data.get("total", 0)
                    completed = data.get("completed", 0)
                    progress = (completed / total * 100) if total > 0 else 0

                    yield {
                        "status": status,
                        "progress": round(progress, 1),
                        "completed": completed,
                        "total": total,
                    }
                except _json.JSONDecodeError:
                    continue

        yield {"status": "success", "progress": 100}
    except Exception as e:
        yield {"error": str(e)}


async def load_model_into_memory() -> bool:
    """Load the model into Ollama memory by sending a minimal request."""
    if not OLLAMA_PKG_AVAILABLE:
        return False
    try:
        client = OllamaAsyncClient(host=OLLAMA_HOST)
        # Send a tiny request to warm up the model
        await client.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Hello"}],
        )
        return True
    except Exception as e:
        logger.error("Failed to load model: %s", e)
        return False


async def unload_model() -> bool:
    """Unload model from Ollama memory. Forces immediate unload by setting keep_alive=0."""
    import requests
    try:
        r = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={"model": MODEL_NAME, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=15,
        )
        logger.info("Unload request status: %s", r.status_code)

        # Verify via /api/ps; retry via /api/chat if still loaded
        try:
            ps = requests.get(f"{OLLAMA_HOST}/api/ps", timeout=5)
            if ps.status_code == 200:
                loaded = [m.get("name", "") for m in ps.json().get("models", [])]
                logger.info("Models still loaded after unload: %s", loaded)
                if any(MODEL_NAME.split(":")[0] in n for n in loaded):
                    logger.warning("Model still loaded — retrying via /api/chat")
                    requests.post(
                        f"{OLLAMA_HOST}/api/chat",
                        json={
                            "model": MODEL_NAME,
                            "messages": [{"role": "user", "content": ""}],
                            "keep_alive": 0,
                            "stream": False,
                        },
                        timeout=15,
                    )
        except Exception as e:
            logger.debug("Could not verify unload: %s", e)

        return True
    except Exception as e:
        logger.error("Failed to unload model: %s", e)
        return False


# ---------------------------------------------------------------------------
# Main agent class
# ---------------------------------------------------------------------------

class RamanAgent:
    """Agentic chat orchestrator for Raman spectroscopy research."""

    def __init__(self, session):
        self.session = session

    async def chat(
        self,
        user_message: str,
        attached_images: Optional[List[str]] = None,
        attach_spectrum: bool = False,
        attach_heatmap: bool = False,
        heatmap_parameter: str = "r_squared",
        attach_peaks: bool = False,
    ) -> AsyncGenerator[dict, None]:
        """
        Process a user message through the agentic loop.

        Yields SSE-style dicts:
            {"type": "text", "content": "..."}
            {"type": "tool_start", "tool": "...", "args": {...}}
            {"type": "tool_result", "tool": "...", "summary": "..."}
            {"type": "source", "source": {...}, "index": N}
            {"type": "done"}
            {"type": "error", "message": "..."}
        """
        if not OLLAMA_PKG_AVAILABLE:
            yield {"type": "error", "message": "Ollama Python package is not installed."}
            return

        # Build the user message content
        content = user_message
        images_for_message = []

        # Attach context if requested
        if attach_peaks:
            peaks_data = _execute_get_current_peaks({}, self.session)
            if "peaks" in peaks_data:
                content += f"\n\n[Attached peak data: {json.dumps(peaks_data, indent=2)}]"

        if attach_spectrum:
            img_data = await asyncio.to_thread(_generate_fit_plot_png, self.session)
            if img_data:
                images_for_message.append(base64.b64encode(img_data).decode())
                content += "\n\n[Attached: current fitted spectrum image]"

        if attach_heatmap:
            img_data = await asyncio.to_thread(
                _generate_heatmap_png, self.session, heatmap_parameter
            )
            if img_data:
                images_for_message.append(base64.b64encode(img_data).decode())
                content += f"\n\n[Attached: heatmap of {heatmap_parameter}]"

        if attached_images:
            images_for_message.extend(attached_images)

        # Build the user message
        user_msg: Dict[str, Any] = {"role": "user", "content": content}
        if images_for_message:
            user_msg["images"] = images_for_message

        # Add to history
        self.session.chat_history.append(user_msg)

        # Trim history if too long
        if len(self.session.chat_history) > MAX_HISTORY_MESSAGES:
            # Keep system-relevant messages at start and recent messages
            self.session.chat_history = self.session.chat_history[-MAX_HISTORY_MESSAGES:]

        # Build messages for Ollama — inject relevant skills
        system_prompt = _build_system_prompt(self.session)

        # Detect relevant skills from the user message and inject them
        relevant_skills = get_relevant_skills(user_message, max_skills=2)
        if relevant_skills:
            skills_text = "\n\n".join(s["workflow"] for s in relevant_skills)
            system_prompt += f"\n\n# ACTIVE WORKFLOWS\nFollow these step-by-step instructions for the current task:\n\n{skills_text}"

        # Immediate status so the UI shows a real, backend-driven label before
        # the first Ollama token arrives. Eliminates the silent wait the user
        # reported where "Thinking…" spun with nothing happening.
        yield {"type": "status", "phase": "thinking", "message": "Reasoning"}

        try:
            client = OllamaAsyncClient(host=OLLAMA_HOST)

            # Agentic loop — unbounded. Terminates only when the model
            # stops issuing tool_calls (which triggers the text-response
            # branch's `return`) or when propose_*_parameters pauses for
            # user input. No artificial round cap.
            while True:
                messages = [
                    {"role": "system", "content": system_prompt},
                    *self.session.chat_history,
                ]

                # Stream Ollama so text appears as it's generated instead of
                # waiting for the full response. Tool calls arrive on the final
                # chunk of each iteration.
                stream = await client.chat(
                    model=MODEL_NAME,
                    messages=messages,
                    tools=TOOLS,
                    stream=True,
                )

                assembled_content = ""
                tool_calls: List[dict] = []
                streamed_any_text = False
                async for chunk in stream:
                    c_msg = chunk.get("message", {}) or {}
                    delta = c_msg.get("content", "")
                    if delta:
                        if not streamed_any_text:
                            streamed_any_text = True
                        assembled_content += delta
                        yield {"type": "text", "content": delta}
                    tc = c_msg.get("tool_calls") or []
                    if tc:
                        tool_calls.extend(tc)
                    if chunk.get("done"):
                        break

                # Reconstruct the assistant message for history
                msg = {
                    "role": "assistant",
                    "content": assembled_content,
                }
                if tool_calls:
                    msg["tool_calls"] = tool_calls

                if tool_calls:
                    # Add assistant message with tool calls to history
                    self.session.chat_history.append(msg)

                    for tc in tool_calls:
                        fn = tc.get("function", {})
                        tool_name = fn.get("name", "")
                        tool_args = fn.get("arguments", {})

                        # Notify frontend about tool execution
                        yield {
                            "type": "tool_start",
                            "tool": tool_name,
                            "args": tool_args,
                        }

                        # Execute tool off the event loop so PDF downloads and
                        # Plotly PNG renders don't block streaming. Progress
                        # events from inside the tool are forwarded via a queue.
                        executor = TOOL_EXECUTORS.get(tool_name)
                        if executor:
                            progress_queue: asyncio.Queue = asyncio.Queue()

                            def _progress_cb(evt: dict, _q=progress_queue) -> None:
                                try:
                                    _q.put_nowait(evt)
                                except Exception:
                                    pass

                            # Executors accept (args, session) historically.
                            # New tools accept (args, session, progress_cb).
                            import inspect
                            sig = inspect.signature(executor)
                            if "progress_cb" in sig.parameters:
                                exec_coro = asyncio.to_thread(
                                    executor, tool_args, self.session, _progress_cb
                                )
                            else:
                                exec_coro = asyncio.to_thread(
                                    executor, tool_args, self.session
                                )
                            exec_task = asyncio.create_task(exec_coro)
                            while not exec_task.done():
                                try:
                                    evt = await asyncio.wait_for(progress_queue.get(), timeout=0.1)
                                    yield {"type": "progress", "tool": tool_name, **evt}
                                except asyncio.TimeoutError:
                                    continue
                            result = await exec_task
                            # Drain any remaining events
                            while not progress_queue.empty():
                                try:
                                    evt = progress_queue.get_nowait()
                                    yield {"type": "progress", "tool": tool_name, **evt}
                                except Exception:
                                    break
                        else:
                            result = {"error": f"Unknown tool: {tool_name}"}

                        # Check for images in result (don't send back to model as text)
                        result_for_model = {}
                        result_has_image = False
                        for k, v in result.items():
                            if k == "image_base64":
                                result_has_image = True
                            else:
                                result_for_model[k] = v

                        # Add tool result to history
                        tool_response_msg: Dict[str, Any] = {
                            "role": "tool",
                            "content": json.dumps(result_for_model, default=str),
                        }
                        # If tool returned an image, include it for the model to see
                        if result_has_image and result.get("image_base64"):
                            tool_response_msg["images"] = [result["image_base64"]]

                        self.session.chat_history.append(tool_response_msg)

                        # If this was propose_mva_figures, emit special event and PAUSE
                        if result.get("_propose_mva_figures") and "figures" in result:
                            figs_for_frontend = []
                            for f in result["figures"]:
                                figs_for_frontend.append({
                                    "model_id": f["model_id"],
                                    "method": f.get("method", ""),
                                    "view": f["view"],
                                    "label": f.get("label", f["view"]),
                                    "name": f.get("name", f"{f['model_id']}::{f['view']}"),
                                })
                            yield {
                                "type": "tool_result",
                                "tool": tool_name,
                                "summary": f"{len(figs_for_frontend)} figures available",
                            }
                            yield {
                                "type": "mva_select",
                                "figures": figs_for_frontend,
                            }
                            yield {"type": "done"}
                            return  # wait for user selection

                        # If this was propose_heatmap_parameters, emit special event and PAUSE
                        if result.get("_propose_params") and "parameters" in result:
                            params_for_frontend = []
                            for p in result["parameters"]:
                                params_for_frontend.append({
                                    "name": p["name"],
                                    "label": p.get("label", p["name"]),
                                    "description": (
                                        f"Median: {p.get('median', '?')}, "
                                        f"P5-P95: [{p.get('p5', '?')}, {p.get('p95', '?')}], "
                                        f"Std: {p.get('std', '?')}"
                                    ) if "median" in p else None,
                                })

                            yield {
                                "type": "tool_result",
                                "tool": tool_name,
                                "summary": f"{len(params_for_frontend)} parameters available",
                            }
                            yield {
                                "type": "parameter_select",
                                "parameters": params_for_frontend,
                            }
                            yield {"type": "done"}
                            return  # Stop the agentic loop, wait for user selection

                        # Notify about sources if search was done
                        if tool_name == "search_literature" and "papers" in result:
                            for src in self.session.chat_sources:
                                yield {
                                    "type": "source",
                                    "source": {
                                        "title": src.get("title", ""),
                                        "authors": src.get("authors", ""),
                                        "year": src.get("year", ""),
                                        "doi": src.get("doi"),
                                        "url": src.get("url"),
                                        # Frontend uses this to decide whether
                                        # to render the "View PDF" button.
                                        "has_pdf": bool(src.get("pdf_bytes")),
                                    },
                                    "index": self.session.chat_sources.index(src),
                                }

                        # Emit image event if tool returned an image
                        if result_has_image and result.get("image_base64"):
                            label = result.get("description", tool_name)
                            yield {
                                "type": "image",
                                "image_base64": result["image_base64"],
                                "label": label,
                                "tool": tool_name,
                            }

                        # Summary for frontend
                        summary = result.get("error") or result.get("message") or ""
                        if tool_name == "search_literature":
                            n = result.get("papers_found", 0)
                            summary = f"Found {n} papers"
                        elif tool_name == "read_paper":
                            if "text" in result:
                                summary = f"Read paper ({len(result['text'])} chars)"
                            else:
                                summary = result.get("error", "Failed to read")
                        elif tool_name == "get_spectrum_image":
                            summary = "Generated spectrum image"
                        elif tool_name == "get_heatmap_image":
                            summary = f"Generated heatmap"
                        elif tool_name == "list_mva_models":
                            n = result.get("count", 0)
                            summary = f"Found {n} MVA model(s)" if n else "No MVA models"
                        elif tool_name == "get_mva_summary":
                            summary = f"Read {result.get('method_label', 'MVA')} summary"
                        elif tool_name == "get_mva_figure_image":
                            summary = f"Rendered {result.get('description', 'MVA figure')}"
                        elif tool_name == "get_feature_matrix_info":
                            summary = f"Inspected {result.get('count', 0)} feature matrix"
                        elif tool_name == "propose_mva_figures":
                            summary = "Listed MVA figures"

                        yield {
                            "type": "tool_result",
                            "tool": tool_name,
                            "summary": summary,
                        }

                    # Continue the loop — model will process tool results
                    continue

                else:
                    # No tool calls — text was already streamed above via
                    # the async-for loop. We just need to post-process the
                    # assembled content (strip placeholders, possibly
                    # auto-generate images from bracket patterns) and commit
                    # to history.
                    assistant_content = assembled_content

                    # Fallback: if model wrote image references in text instead
                    # of calling the tool, detect them and auto-generate images.
                    import re as _re

                    # Patterns that indicate the model wanted to show a spectrum
                    _spectrum_patterns = [
                        r'\[get_spectrum_image\]',
                        r'\[spectrum_image\]',
                        r'\[Image[^\]]*spectrum[^\]]*\]',
                        r'\[Image[^\]]*fit[^\]]*\]',
                        r'\[Fitted[^\]]*spectrum[^\]]*\]',
                        r'\[Spectrum[^\]]*plot[^\]]*\]',
                        r'\[Image[^\]]*peak[^\]]*\]',
                    ]
                    _heatmap_patterns = [
                        r'\[get_heatmap_image\]',
                        r'\[heatmap_image\]',
                        r'\[Image[^\]]*heatmap[^\]]*\]',
                        r'\[Image[^\]]*map[^\]]*\]',
                        r'\[Heatmap[^\]]*\]',
                    ]

                    generated_spectrum = False
                    generated_heatmap = False

                    for pat in _spectrum_patterns:
                        if _re.search(pat, assistant_content, _re.IGNORECASE):
                            assistant_content = _re.sub(pat, '', assistant_content, flags=_re.IGNORECASE)
                            if not generated_spectrum and self.session.fit_params is not None:
                                generated_spectrum = True
                                executor = TOOL_EXECUTORS.get("get_spectrum_image")
                                if executor:
                                    result = await asyncio.to_thread(executor, {}, self.session)
                                    if result.get("image_base64"):
                                        yield {
                                            "type": "image",
                                            "image_base64": result["image_base64"],
                                            "label": result.get("description", "Fitted spectrum"),
                                            "tool": "get_spectrum_image",
                                        }

                    for pat in _heatmap_patterns:
                        if _re.search(pat, assistant_content, _re.IGNORECASE):
                            assistant_content = _re.sub(pat, '', assistant_content, flags=_re.IGNORECASE)
                            if not generated_heatmap:
                                generated_heatmap = True
                                # Only attempt the fallback if a map was
                                # actually run — avoids the 'no map results'
                                # error that used to fire on every text response
                                # the model decorated with a heatmap placeholder.
                                if self.session.map_results and "r_squared" in self.session.map_results:
                                    executor = TOOL_EXECUTORS.get("get_heatmap_image")
                                    if executor:
                                        result = await asyncio.to_thread(
                                            executor, {"parameter": "r_squared"}, self.session
                                        )
                                        if result.get("image_base64"):
                                            yield {
                                                "type": "image",
                                                "image_base64": result["image_base64"],
                                                "label": result.get("description", "Heatmap"),
                                                "tool": "get_heatmap_image",
                                            }

                    # Clean up any remaining bracket placeholders
                    assistant_content = _re.sub(
                        r'\[(?:Image|get_)\s*[^\]]*\]', '', assistant_content, flags=_re.IGNORECASE
                    ).strip()

                    # Add to history (text itself was already streamed to the
                    # client incrementally during the async-for loop above, so
                    # we do NOT re-chunk or re-emit).
                    self.session.chat_history.append({
                        "role": "assistant",
                        "content": assistant_content,
                    })

                    # If post-processing stripped placeholders and the model
                    # didn't emit any text but we generated images as fallback,
                    # still emit the cleaned text once at the end.
                    if not streamed_any_text and assistant_content:
                        yield {"type": "text", "content": assistant_content}

                    yield {"type": "done"}
                    return

        except Exception as e:
            logger.error("Agent chat error: %s", e, exc_info=True)
            yield {"type": "error", "message": f"Error: {str(e)}"}
