"""
Literature metadata search for Spectra's AI assistant.

This module returns publication *metadata* (title, authors, year, DOI, URL).
It does NOT download or redistribute full-text PDFs: the assistant cites
papers by DOI and reference, and the user follows the DOI themselves if
they want to read the paper.

Previous versions attempted to auto-download full text via Unpaywall,
OpenAlex, arXiv, and Sci-Hub. That path has been removed on purpose: we
only surface legal metadata now.
"""

import logging
import re
import time
import urllib.parse
from typing import Any, Dict, List

import requests

# Optional: Google Scholar via the scholarly library. Graceful degradation
# if not installed.
try:
    from scholarly import scholarly
    SCHOLARLY_AVAILABLE = True
except ImportError:
    scholarly = None  # type: ignore
    SCHOLARLY_AVAILABLE = False


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. search_google_scholar  (metadata only)
# ---------------------------------------------------------------------------

def search_google_scholar(query: str, num_results: int = 5) -> List[Dict[str, Any]]:
    """
    Search Google Scholar via the scholarly library. Returns only metadata
    — titles, authors, year, DOI, URL — so the assistant can cite the
    papers. No PDFs are downloaded.

    Returns an empty list if scholarly is not available or the search fails;
    callers should handle that gracefully.
    """
    if not SCHOLARLY_AVAILABLE:
        logger.warning("scholarly not installed — Google Scholar search disabled")
        return []

    try:
        from scholarly import ProxyGenerator

        pg = ProxyGenerator()
        try:
            if pg.FreeProxies():
                scholarly.use_proxy(pg)
        except Exception:
            pass  # Fall through without proxy

        search_query = scholarly.search_pubs(query)
        results: List[Dict[str, Any]] = []
        max_attempts = min(num_results, 8)

        for i in range(max_attempts):
            try:
                if i > 0:
                    time.sleep(0.5)  # polite rate limit

                pub = next(search_query)
                bib = pub.get("bib", {})

                pub_info: Dict[str, Any] = {
                    "title": bib.get("title", "No title"),
                    "authors": bib.get("author", "Unknown authors"),
                    "year": bib.get("pub_year", "Unknown year"),
                    "url": pub.get("pub_url") or pub.get("eprint_url"),
                    "citation": (
                        f"{bib.get('author', 'Unknown')}, "
                        f"{bib.get('title', 'No title')}, "
                        f"{bib.get('pub_year', 'Unknown')}"
                    ),
                }

                # Extract DOI if present either in bib or URL.
                doi = None
                if "doi" in bib:
                    doi = bib["doi"]
                elif pub_info["url"]:
                    m = re.search(r"(10\.\d{4,}(?:\.\d+)*\/[^\s]+)", pub_info["url"])
                    if m:
                        doi = m.group(1)
                pub_info["doi"] = doi

                # Only publications we can actually cite (need URL or DOI).
                if pub_info["url"] or pub_info["doi"]:
                    results.append(pub_info)

            except StopIteration:
                break
            except Exception:
                continue

        return results

    except Exception as e:
        logger.error("Google Scholar search failed: %s", e)
        return []


# ---------------------------------------------------------------------------
# 2. enrich_with_openalex_abstract  (legal abstract fetch, optional)
# ---------------------------------------------------------------------------

def enrich_with_openalex_abstract(doi: str, timeout: int = 8) -> str:
    """
    Fetch the abstract of a paper from OpenAlex. OpenAlex is a fully legal,
    free, CC0 metadata service — it stores abstracts as an inverted index,
    not the full paper text. Returns an empty string on any failure.

    The abstract gives the model enough to cite specific findings without
    having to download any copyrighted full-text.
    """
    if not doi:
        return ""
    try:
        api = f"https://api.openalex.org/works/doi:{urllib.parse.quote(doi, safe='/:')}"
        r = requests.get(
            api,
            timeout=timeout,
            headers={"User-Agent": "Spectra/2.0 (mailto:michele.zanotti@orizon.one)"},
        )
        if r.status_code != 200:
            return ""
        data = r.json()
        inv = data.get("abstract_inverted_index") or {}
        if not inv:
            return ""
        # Rebuild the abstract from the inverted index.
        positions: List[tuple[int, str]] = []
        for word, idxs in inv.items():
            for idx in idxs:
                positions.append((idx, word))
        positions.sort()
        return " ".join(w for _, w in positions)
    except Exception as e:
        logger.debug("OpenAlex abstract fetch failed for %s: %s", doi, e)
        return ""
