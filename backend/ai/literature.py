"""
Literature search and PDF extraction module for Raman spectroscopy application.

Provides functions to search scientific literature (Google Scholar, Brave),
download and extract PDF content from open-access sources (Unpaywall,
OpenAlex, arXiv) and Sci-Hub as a fallback. Results are disk-cached so
re-queries for the same DOI don't hit the network.

These functions are used as tools by the agentic chat system (ai/agent.py).
"""

import hashlib
import logging
import os
import re
import time
import urllib.parse
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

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

    Also checks the disk cache first — repeat downloads of the same DOI
    are instant.
    """
    if not doi:
        return None

    # Clean DOI
    doi = doi.strip().rstrip('.,;')

    # Disk cache check — avoids hitting mirrors twice for the same paper.
    try:
        cached = _cache_get(doi, None)
        if cached:
            logger.info("PDF cache hit for %s (%d KB)", doi, len(cached) // 1024)
            return cached
    except Exception:
        pass

    mirrors = sci_hub_mirrors or SCI_HUB_MIRRORS

    session = requests.Session()

    for mirror in mirrors:
        try:
            logger.info("Trying Sci-Hub mirror: %s/%s", mirror, doi)
            data = _try_mirror(mirror, doi, session)
            if data:
                logger.info("Success from %s (%d KB)", mirror, len(data) // 1024)
                try:
                    _cache_put(doi, None, data)
                except Exception:
                    pass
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

    # Try the unified OA-first resolver (Unpaywall → OpenAlex → arXiv → Sci-Hub)
    if doi or url:
        pdf_content = resolve_pdf(doi=doi, url=url, sci_hub_mirrors=sci_hub_mirrors)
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


# ---------------------------------------------------------------------------
# 6. Open-access resolvers (Unpaywall / OpenAlex / arXiv) + unified resolver
# ---------------------------------------------------------------------------

UNPAYWALL_EMAIL = os.environ.get("UNPAYWALL_EMAIL", "ramanlab@localhost")

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


def _pdf_cache_dir() -> Path:
    """Return the per-user PDF cache directory, creating it on demand."""
    cache_root = Path(os.environ.get("RAMANLAB_CACHE") or (Path.home() / ".cache" / "ramanlab"))
    cache_dir = cache_root / "papers"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        # Fall back to /tmp if the home cache isn't writable
        cache_dir = Path("/tmp/ramanlab_papers")
        cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _cache_key(doi: Optional[str], url: Optional[str]) -> str:
    key = (doi or "") + "|" + (url or "")
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def _cache_get(doi: Optional[str], url: Optional[str]) -> Optional[bytes]:
    if not doi and not url:
        return None
    path = _pdf_cache_dir() / f"{_cache_key(doi, url)}.pdf"
    if path.is_file():
        try:
            data = path.read_bytes()
            if len(data) > 20_000 and data[:5].startswith(b"%PDF"):
                return data
        except Exception:
            pass
    return None


def _cache_put(doi: Optional[str], url: Optional[str], pdf: bytes) -> None:
    if not doi and not url:
        return
    if not pdf or len(pdf) < 20_000 or not pdf[:5].startswith(b"%PDF"):
        return
    try:
        path = _pdf_cache_dir() / f"{_cache_key(doi, url)}.pdf"
        path.write_bytes(pdf)
    except Exception:
        pass


def _fetch_pdf_url(url: str, timeout: int = 25) -> Optional[bytes]:
    """Fetch a URL and return bytes if it looks like a PDF."""
    try:
        r = requests.get(url, headers=_BROWSER_HEADERS, timeout=timeout, allow_redirects=True)
        if r.status_code != 200:
            return None
        ctype = r.headers.get("Content-Type", "").lower()
        if "pdf" in ctype or r.content[:5].startswith(b"%PDF"):
            if len(r.content) >= 20_000:
                return r.content
    except Exception as e:
        logger.debug("Fetch %s failed: %s", url, e)
    return None


def resolve_via_unpaywall(doi: str, email: Optional[str] = None) -> Optional[bytes]:
    """Try Unpaywall (legal open-access). Returns PDF bytes or None."""
    if not doi:
        return None
    em = email or UNPAYWALL_EMAIL
    api = f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi, safe='')}?email={urllib.parse.quote(em)}"
    try:
        r = requests.get(api, timeout=12)
        if r.status_code != 200:
            return None
        data = r.json()
        candidates: List[str] = []
        best = data.get("best_oa_location") or {}
        for key in ("url_for_pdf", "url"):
            if best.get(key):
                candidates.append(best[key])
        for loc in data.get("oa_locations", []) or []:
            for key in ("url_for_pdf", "url"):
                if loc.get(key):
                    candidates.append(loc[key])
        # Dedupe preserving order
        seen = set()
        uniq = []
        for u in candidates:
            if u not in seen:
                seen.add(u)
                uniq.append(u)
        for u in uniq[:5]:
            pdf = _fetch_pdf_url(u)
            if pdf:
                return pdf
    except Exception as e:
        logger.debug("Unpaywall lookup failed for %s: %s", doi, e)
    return None


def resolve_via_openalex(doi: str) -> Optional[bytes]:
    """Try OpenAlex (legal open-access). Returns PDF bytes or None."""
    if not doi:
        return None
    api = f"https://api.openalex.org/works/doi:{urllib.parse.quote(doi, safe='/:')}"
    try:
        r = requests.get(api, timeout=12, headers={"User-Agent": _BROWSER_HEADERS["User-Agent"]})
        if r.status_code != 200:
            return None
        data = r.json()
        oa = data.get("open_access", {}) or {}
        candidates = []
        if oa.get("oa_url"):
            candidates.append(oa["oa_url"])
        best = data.get("best_oa_location") or {}
        if best.get("pdf_url"):
            candidates.append(best["pdf_url"])
        for loc in (data.get("locations") or []):
            if loc.get("pdf_url"):
                candidates.append(loc["pdf_url"])
        seen = set()
        for u in candidates:
            if u in seen:
                continue
            seen.add(u)
            pdf = _fetch_pdf_url(u)
            if pdf:
                return pdf
    except Exception as e:
        logger.debug("OpenAlex lookup failed for %s: %s", doi, e)
    return None


def resolve_via_arxiv(title: Optional[str], authors: Optional[str] = None) -> Optional[bytes]:
    """Try the arXiv API by title (+authors)."""
    if not title:
        return None
    try:
        # Build a simple title-based query
        clean_title = re.sub(r"[^\w\s]", " ", title)[:150].strip()
        q_parts = [f'ti:"{clean_title}"']
        if authors:
            first_author = str(authors).split(",")[0].split(" and ")[0].strip()
            if first_author:
                q_parts.append(f'au:"{first_author}"')
        q = "+AND+".join(q_parts)
        api = f"http://export.arxiv.org/api/query?search_query={q}&max_results=3"
        r = requests.get(api, timeout=12, headers={"User-Agent": _BROWSER_HEADERS["User-Agent"]})
        if r.status_code != 200:
            return None
        # Parse Atom feed: look for <link title="pdf" href="...">
        pdf_urls = re.findall(r'<link[^>]*title="pdf"[^>]*href="([^"]+)"', r.text)
        if not pdf_urls:
            pdf_urls = re.findall(r'<id>\s*(http[^<]*arxiv\.org/abs/[^<]+)', r.text)
            pdf_urls = [u.replace("/abs/", "/pdf/") + ".pdf" for u in pdf_urls]
        for u in pdf_urls[:2]:
            pdf = _fetch_pdf_url(u)
            if pdf:
                return pdf
    except Exception as e:
        logger.debug("arXiv lookup failed for '%s': %s", title, e)
    return None


def resolve_pdf(
    doi: Optional[str] = None,
    url: Optional[str] = None,
    title: Optional[str] = None,
    authors: Optional[str] = None,
    progress_cb: Optional[Callable[[dict], None]] = None,
    sci_hub_mirrors: Optional[List[str]] = None,
) -> Optional[bytes]:
    """Unified PDF resolver. Tries open-access sources FIRST, then Sci-Hub.

    Order:
      0. Disk cache hit (instant)
      1. Unpaywall (legal OA, highest yield for OA papers)
      2. OpenAlex (complements Unpaywall)
      3. arXiv (preprints by title/author)
      4. Sci-Hub mirrors (sequential, short timeout each)
      5. Direct URL as last resort

    `progress_cb` receives dicts like:
        {"stage": "unpaywall", "status": "trying"|"ok"|"fail", "detail": "..."}
    """

    def _pg(stage: str, status: str, detail: str = "") -> None:
        if progress_cb is None:
            return
        try:
            progress_cb({"stage": stage, "status": status, "detail": detail})
        except Exception:
            pass

    # 0. Cache
    cached = _cache_get(doi, url)
    if cached:
        _pg("cache", "ok", f"{len(cached) // 1024} KB (disk)")
        return cached

    # 1. Unpaywall
    if doi:
        _pg("unpaywall", "trying", doi)
        pdf = resolve_via_unpaywall(doi)
        if pdf:
            _pg("unpaywall", "ok", f"{len(pdf) // 1024} KB")
            _cache_put(doi, url, pdf)
            return pdf
        _pg("unpaywall", "fail", "no OA copy")

    # 2. OpenAlex
    if doi:
        _pg("openalex", "trying", doi)
        pdf = resolve_via_openalex(doi)
        if pdf:
            _pg("openalex", "ok", f"{len(pdf) // 1024} KB")
            _cache_put(doi, url, pdf)
            return pdf
        _pg("openalex", "fail", "no OA copy")

    # 3. arXiv by title
    if title:
        _pg("arxiv", "trying", title[:60])
        pdf = resolve_via_arxiv(title, authors)
        if pdf:
            _pg("arxiv", "ok", f"{len(pdf) // 1024} KB")
            _cache_put(doi, url, pdf)
            return pdf
        _pg("arxiv", "fail", "no arXiv match")

    # 4. Sci-Hub mirrors (sequential with short timeout per mirror).
    if doi:
        mirrors = sci_hub_mirrors or SCI_HUB_MIRRORS
        session = requests.Session()
        for mirror in mirrors:
            short = mirror.replace("https://", "").replace("http://", "")
            _pg("sci-hub", "trying", short)
            try:
                data = _try_mirror(mirror, doi, session)
                if data:
                    _pg("sci-hub", "ok", f"{short}: {len(data) // 1024} KB")
                    _cache_put(doi, url, data)
                    return data
                _pg("sci-hub", "fail", f"{short}: no PDF")
            except Exception as e:
                _pg("sci-hub", "fail", f"{short}: {e}")

    # 5. Direct URL
    if url:
        _pg("direct", "trying", url[:80])
        pdf = _fetch_pdf_url(url)
        if pdf:
            _pg("direct", "ok", f"{len(pdf) // 1024} KB")
            _cache_put(doi, url, pdf)
            return pdf
        _pg("direct", "fail", "no PDF at URL")

    return None


