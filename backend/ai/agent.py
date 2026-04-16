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
MAX_TOOL_ROUNDS = 8          # safety: max agentic iterations per message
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
]


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

def _execute_search_literature(args: dict, session) -> dict:
    """Execute the search_literature tool.

    Searches Google Scholar, then automatically attempts to download and extract
    text from each paper found (via Sci-Hub / direct URL). Returns both metadata
    and extracted text snippets so the model has immediate access to content.
    """
    if not LITERATURE_AVAILABLE:
        return {"error": "Literature search libraries not installed (scholarly, requests)."}

    query = args.get("query", "")
    if not query:
        return {"error": "No query provided."}

    try:
        results = search_google_scholar(query, num_results=5)
        if not results:
            return {"papers": [], "message": "No papers found. Try a different query."}

        summaries = []
        texts_extracted = 0
        import time as _time
        first_download = True

        for pub in results:
            # Avoid duplicates
            existing_dois = {s.get("doi") for s in session.chat_sources if s.get("doi")}
            existing_titles = {s.get("title", "").lower() for s in session.chat_sources}
            if pub.get("doi") and pub["doi"] in existing_dois:
                continue
            if pub.get("title", "").lower() in existing_titles:
                continue

            # Polite rate limit between Sci-Hub downloads (same as scarica_papers.py)
            if not first_download:
                _time.sleep(1.5)
            first_download = False

            # Attempt to download PDF and extract text
            extracted_text = ""
            pdf_bytes = None
            try:
                doi = pub.get("doi")
                url = pub.get("url", "")
                if doi:
                    from ai.literature import download_from_scihub
                    pdf_bytes = download_from_scihub(doi)
                    if pdf_bytes:
                        logger.info("Downloaded PDF for %s (%d KB)", doi, len(pdf_bytes) // 1024)
                if pdf_bytes:
                    extracted_text = extract_text_from_pdf(pdf_bytes)
                elif doi or url:
                    extracted_text = download_and_extract_pdf(url=url, doi=doi)
            except Exception as dl_err:
                logger.warning("Download failed for '%s': %s", pub.get("title", ""), dl_err)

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
                # Include a text snippet for the model
                snippet = extracted_text[:2000].replace("\n", " ").strip()
                s += f"\n  TEXT EXCERPT: {snippet}..."
            else:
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
    """Generate and return heatmap image as base64."""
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

    img = _generate_heatmap_png(session, parameter, z_min=z_min, z_max=z_max, colorscale=colorscale)
    if img is None:
        # List available parameters to help the model
        if session.map_results:
            avail = [k for k in session.map_results.keys() if k != "popt_json"]
            return {"error": f"Parameter '{parameter}' not found. Available: {', '.join(avail)}"}
        return {"error": "No map results available. Run map analysis first."}
    return {"image_base64": base64.b64encode(img).decode(), "description": f"Heatmap: {parameter}"}


# Tool dispatcher
TOOL_EXECUTORS = {
    "search_literature": _execute_search_literature,
    "read_paper": _execute_read_paper,
    "get_current_peaks": _execute_get_current_peaks,
    "get_analysis_summary": _execute_get_analysis_summary,
    "get_spectrum_image": _execute_get_spectrum_image,
    "propose_heatmap_parameters": _execute_propose_heatmap_parameters,
    "get_heatmap_image": _execute_get_heatmap_image,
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
- When searching, the tool automatically downloads and extracts text from papers via Sci-Hub
- You'll receive text excerpts directly — use them to cite specific findings
- Always cite: author, year, and specific wavenumber values mentioned
- After searching, provide a detailed analysis comparing literature values with the user's peaks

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
            img_data = _generate_fit_plot_png(self.session)
            if img_data:
                images_for_message.append(base64.b64encode(img_data).decode())
                content += "\n\n[Attached: current fitted spectrum image]"

        if attach_heatmap:
            img_data = _generate_heatmap_png(self.session, heatmap_parameter)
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

        try:
            client = OllamaAsyncClient(host=OLLAMA_HOST)

            # Agentic loop
            for round_num in range(MAX_TOOL_ROUNDS):
                messages = [
                    {"role": "system", "content": system_prompt},
                    *self.session.chat_history,
                ]

                # Call Ollama
                response = await client.chat(
                    model=MODEL_NAME,
                    messages=messages,
                    tools=TOOLS,
                    stream=False,
                )

                msg = response.get("message", {})
                tool_calls = msg.get("tool_calls")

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

                        # Execute tool
                        executor = TOOL_EXECUTORS.get(tool_name)
                        if executor:
                            result = executor(tool_args, self.session)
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

                        yield {
                            "type": "tool_result",
                            "tool": tool_name,
                            "summary": summary,
                        }

                    # Continue the loop — model will process tool results
                    continue

                else:
                    # No tool calls — model produced a text response
                    assistant_content = msg.get("content", "")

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
                            if not generated_spectrum:
                                generated_spectrum = True
                                executor = TOOL_EXECUTORS.get("get_spectrum_image")
                                if executor:
                                    result = executor({}, self.session)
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
                                executor = TOOL_EXECUTORS.get("get_heatmap_image")
                                if executor:
                                    result = executor({"parameter": "r_squared"}, self.session)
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

                    # Add to history
                    self.session.chat_history.append({
                        "role": "assistant",
                        "content": assistant_content,
                    })

                    # Stream text in chunks for better UX
                    chunk_size = 80
                    for i in range(0, len(assistant_content), chunk_size):
                        yield {
                            "type": "text",
                            "content": assistant_content[i:i + chunk_size],
                        }
                        await asyncio.sleep(0.01)

                    yield {"type": "done"}
                    return

            # If we exhausted all rounds
            yield {
                "type": "text",
                "content": "I've reached the maximum number of tool calls for this message. Please ask a follow-up question if you need more information.",
            }
            yield {"type": "done"}

        except Exception as e:
            logger.error("Agent chat error: %s", e, exc_info=True)
            yield {"type": "error", "message": f"Error: {str(e)}"}
