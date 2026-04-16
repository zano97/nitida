"""
Literature search and PDF extraction module for Raman spectroscopy application.

Provides functions to search scientific literature (Google Scholar, Brave),
download and extract PDF content from Sci-Hub and direct URLs.

These functions are used as tools by the agentic chat system (ai/agent.py).
"""

import logging
import re
import time
import urllib.parse
from io import BytesIO
from typing import Any, Dict, List, Optional

import requests

# Optional heavy dependencies -- imported at module level so that callers
# can check availability without catching ImportError on every call.
try:
    from scholarly import scholarly
    SCHOLARLY_AVAILABLE = True
except ImportError:
    scholarly = None  # type: ignore
    SCHOLARLY_AVAILABLE = False

try:
    from PyPDF2 import PdfReader
    PYPDF2_AVAILABLE = True
except ImportError:
    PdfReader = None  # type: ignore
    PYPDF2_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BeautifulSoup = None  # type: ignore
    BS4_AVAILABLE = False

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. search_google_scholar
# ---------------------------------------------------------------------------

def search_google_scholar(query: str, num_results: int = 5) -> List[Dict[str, Any]]:
    """
    Search Google Scholar for publications using the *scholarly* library.

    Uses proxies to avoid blocking and implements proper error handling.
    If the scholarly library is not installed the function returns an empty
    list instead of raising.

    Args:
        query: Search query string.
        num_results: Maximum number of results to return.

    Returns:
        List of dicts, each containing keys:
            title, authors, year, url, citation, doi.
    """
    if not SCHOLARLY_AVAILABLE:
        logger.warning("scholarly library is not installed -- skipping Google Scholar search")
        return []

    try:
        from scholarly import ProxyGenerator

        # Configure proxy -- crucial for avoiding blocks
        pg = ProxyGenerator()

        try:
            logger.info("Setting up Google Scholar proxies...")
            success = pg.FreeProxies()
            if success:
                scholarly.use_proxy(pg)
        except Exception:
            # Continue without proxy if setup fails
            pass

        # Perform search with rate limiting
        search_query = scholarly.search_pubs(query)
        results: List[Dict[str, Any]] = []

        # Limit results to avoid excessive requests
        max_attempts = min(num_results, 8)

        for i in range(max_attempts):
            try:
                # Add small delay between requests to avoid rate limiting
                if i > 0:
                    time.sleep(0.5)

                pub = next(search_query)

                # Extract publication metadata
                bib = pub.get('bib', {})
                pub_info: Dict[str, Any] = {
                    'title': bib.get('title', 'No title'),
                    'authors': bib.get('author', 'Unknown authors'),
                    'year': bib.get('pub_year', 'Unknown year'),
                    'url': pub.get('pub_url', None) or pub.get('eprint_url', None),
                    'citation': (
                        f"{bib.get('author', 'Unknown')}, "
                        f"{bib.get('title', 'No title')}, "
                        f"{bib.get('pub_year', 'Unknown')}"
                    ),
                }

                # Extract DOI if available
                doi = None
                if 'doi' in bib:
                    doi = bib['doi']
                elif pub_info['url']:
                    doi_match = re.search(r'(10\.\d{4,}(?:\.\d+)*\/[^\s]+)', pub_info['url'])
                    if doi_match:
                        doi = doi_match.group(1)

                pub_info['doi'] = doi

                # Only add publications with accessible URLs or DOIs
                if pub_info['url'] or pub_info['doi']:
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
# 2. search_brave_search
# ---------------------------------------------------------------------------

def search_brave_search(query: str, brave_api_key: str, count: int = 5) -> List[Dict[str, Any]]:
    """
    Use Brave Search API to find relevant PDF links.

    Args:
        query: Search query string.
        brave_api_key: Brave Search API subscription token.
        count: Maximum number of results to request.

    Returns:
        List of dicts with keys: title, url, doi, description, citation.
    """
    if not brave_api_key:
        return []

    encoded_query = urllib.parse.quote(query + " filetype:pdf Raman spectroscopy")
    url = f"https://api.search.brave.com/res/v1/web/search?q={encoded_query}&count={count}"

    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": brave_api_key,
    }

    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()

        results: List[Dict[str, Any]] = []
        for item in data.get("web", {}).get("results", []):
            if item.get("url", "").endswith(".pdf"):
                # Try to extract a DOI from the URL
                doi = None
                doi_match = re.search(r'(10\.\d{4,}(?:\.\d+)*\/\S+)', item.get("url", ""))
                if doi_match:
                    doi = doi_match.group(1)

                results.append({
                    'title': item.get("title", "Unknown Title"),
                    'url': item.get("url"),
                    'doi': doi,
                    'description': item.get("description", "No description available"),
                    'citation': f"{item.get('title', 'Unknown Title')}, Retrieved from {item.get('url')}",
                })

        return results

    except Exception as e:
        logger.warning("Error searching Brave: %s", e)
        return []


# ---------------------------------------------------------------------------
# 3. download_from_scihub
# ---------------------------------------------------------------------------

SCI_HUB_MIRRORS = [
    "https://sci-hub.se",
    "https://sci-hub.ru",
    "https://sci-hub.st",
    "https://sci-hub.ee",
    "https://sci-hub.wf",
    "https://sci-hub.ren",
]

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    ),
}


def _try_mirror(mirror: str, doi: str, session: requests.Session) -> Optional[bytes]:
    """Try a single Sci-Hub mirror. Returns PDF bytes or None.

    Robust PDF URL detection: tries iframe#pdf, iframe, embed, object,
    onclick location.href anchor, buttons, and any anchor with a .pdf href.
    """
    try:
        r = session.get(
            f"{mirror}/{doi}", headers=_HEADERS, timeout=25, allow_redirects=True,
        )
    except Exception:
        return None
    if r.status_code != 200:
        return None

    # Direct PDF response
    if "application/pdf" in r.headers.get("Content-Type", ""):
        return r.content

    if not BS4_AVAILABLE:
        return None

    # Detect "article not found" pages (returned as 200 with HTML)
    text_lower = r.text.lower()[:4000]
    bad_markers = [
        "article not found",
        "статья не найдена",
        "unfortunately, sci-hub doesn",
    ]
    if any(m in text_lower for m in bad_markers):
        return None

    soup = BeautifulSoup(r.text, "html.parser")

    src = None

    # 1) iframe#pdf (most common)
    el = soup.select_one("iframe#pdf")
    if el and el.get("src"):
        src = el["src"]

    # 2) any iframe / embed / object
    if not src:
        for tag, attr in [("iframe", "src"), ("embed", "src"), ("object", "data")]:
            el = soup.select_one(tag)
            if el and el.get(attr):
                src = el[attr]
                break

    # 3) onclick location.href anchor
    if not src:
        a = soup.select_one("a[onclick*='location.href']")
        if a and a.get("href"):
            src = a["href"]

    # 4) button with onclick referencing a PDF
    if not src:
        import re as _re
        for btn in soup.select("button[onclick], a[onclick]"):
            oc = btn.get("onclick", "")
            m = _re.search(r"['\"]([^'\"]*\.pdf[^'\"]*)['\"]", oc)
            if m:
                src = m.group(1)
                break

    # 5) any anchor with a .pdf URL
    if not src:
        for a in soup.select("a[href]"):
            href = a.get("href", "")
            if ".pdf" in href.lower():
                src = href
                break

    if not src:
        return None

    # Make URL absolute
    if src.startswith("//"):
        src = "https:" + src
    elif not src.startswith("http"):
        src = mirror + (src if src.startswith("/") else "/" + src)

    try:
        pdf = session.get(src, headers=_HEADERS, timeout=60).content
    except Exception:
        return None

    # Validate: must be >20KB and start with %PDF
    if len(pdf) < 20_000 or not pdf[:5].startswith(b"%PDF"):
        return None

    return pdf


def download_from_scihub(doi: str, sci_hub_mirrors: Optional[List[str]] = None) -> Optional[bytes]:
    """
    Download a paper from Sci-Hub using its DOI.

    Tries each mirror in order and returns the raw PDF bytes on the first
    successful download, or ``None`` if all mirrors fail.
    """
    if not doi:
        return None

    # Clean DOI
    doi = doi.strip().rstrip('.,;')
    mirrors = sci_hub_mirrors or SCI_HUB_MIRRORS

    session = requests.Session()

    for mirror in mirrors:
        try:
            logger.info("Trying Sci-Hub mirror: %s/%s", mirror, doi)
            data = _try_mirror(mirror, doi, session)
            if data:
                logger.info("Success from %s (%d KB)", mirror, len(data) // 1024)
                return data
        except Exception as e:
            logger.debug("Mirror %s failed for %s: %s", mirror, doi, e)
            continue

    return None


# ---------------------------------------------------------------------------
# 4. extract_text_from_pdf
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_content: bytes) -> str:
    """
    Extract text from raw PDF bytes.

    Args:
        pdf_content: The raw bytes of a PDF file.

    Returns:
        Extracted text (truncated to 50 000 characters), or an empty string
        on failure.
    """
    if not PYPDF2_AVAILABLE:
        logger.warning("PyPDF2 is not installed -- cannot extract PDF text")
        return ""

    try:
        pdf_file = BytesIO(pdf_content)
        pdf_reader = PdfReader(pdf_file)

        text = ""
        for page_num in range(len(pdf_reader.pages)):
            text += pdf_reader.pages[page_num].extract_text() + "\n"

        # Limit text length to avoid token limits
        if len(text) > 50000:
            text = text[:50000] + "...[text truncated due to length]"

        return text
    except Exception as e:
        logger.warning("Error extracting text from PDF: %s", e)
        return ""


# ---------------------------------------------------------------------------
# 5. download_and_extract_pdf
# ---------------------------------------------------------------------------

def download_and_extract_pdf(
    url: str,
    doi: Optional[str] = None,
    sci_hub_mirrors: Optional[List[str]] = None,
) -> str:
    """
    Download a PDF from a URL or DOI and extract its text content.

    The function first tries Sci-Hub (if a DOI is provided), then falls back
    to a direct HTTP download.  If the response is HTML rather than PDF it
    extracts the visible text from the HTML.

    Args:
        url: Direct URL to attempt download from.
        doi: Optional DOI for Sci-Hub lookup.
        sci_hub_mirrors: Optional list of Sci-Hub mirror base URLs.

    Returns:
        Extracted text (possibly truncated), or an empty string on failure.
    """
    if sci_hub_mirrors is None:
        sci_hub_mirrors = SCI_HUB_MIRRORS

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": "https://scholar.google.com/",
    }

    # First, if we have a DOI, try Sci-Hub
    if doi:
        logger.info("Attempting to download paper with DOI: %s via Sci-Hub", doi)
        pdf_content = download_from_scihub(doi, sci_hub_mirrors)
        if pdf_content:
            return extract_text_from_pdf(pdf_content)

    # If no DOI or Sci-Hub failed, try direct download
    try:
        session = requests.Session()
        response = session.get(url, headers=headers, timeout=30, allow_redirects=True)

        if response.status_code == 200:
            if "application/pdf" in response.headers.get("Content-Type", ""):
                return extract_text_from_pdf(response.content)
            else:
                if BS4_AVAILABLE:
                    soup = BeautifulSoup(response.content, 'html.parser')
                    text = soup.get_text(separator='\n', strip=True)
                    return text[:50000] if len(text) > 50000 else text

    except Exception as e:
        logger.warning("Error downloading or processing document: %s", e)

    return ""


