"""
Literature analysis module for Raman spectroscopy application.

Provides functions to search scientific literature (Google Scholar, Brave),
download and extract PDF content, analyse texts with the Claude API, and
orchestrate the full literature-analysis workflow.

All Streamlit dependencies have been removed.  UI feedback is replaced by
Python logging and an optional *progress_callback* callable.
"""

import json
import logging
import re
import time
import urllib.parse
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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

try:
    from anthropic import Anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    Anthropic = None  # type: ignore
    ANTHROPIC_AVAILABLE = False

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

def download_from_scihub(doi: str, sci_hub_mirrors: List[str]) -> Optional[bytes]:
    """
    Download a paper from Sci-Hub using its DOI.

    Tries each mirror in order and returns the raw PDF bytes on the first
    successful download, or ``None`` if all mirrors fail.

    Args:
        doi: Digital Object Identifier for the paper.
        sci_hub_mirrors: Ordered list of Sci-Hub base URLs to try.

    Returns:
        Raw PDF content as bytes, or None.
    """
    # Clean the DOI -- remove any trailing punctuation or spaces
    doi = doi.strip().rstrip('.,;')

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

    for sci_hub_url in sci_hub_mirrors:
        try:
            request_url = f"{sci_hub_url}/{doi}"
            logger.info("Trying Sci-Hub mirror: %s", request_url)

            session = requests.Session()
            response = session.get(request_url, headers=headers, allow_redirects=True, timeout=10)

            if response.status_code != 200:
                continue

            # Check if the response is already a PDF
            if "application/pdf" in response.headers.get("Content-Type", ""):
                return response.content
            else:
                if not BS4_AVAILABLE:
                    continue

                # Parse HTML for PDF link
                soup = BeautifulSoup(response.text, "html.parser")

                pdf_url = None

                # Try iframe (most common in Sci-Hub)
                pdf_iframe = soup.select_one("iframe#pdf")
                if pdf_iframe and "src" in pdf_iframe.attrs:
                    pdf_url = pdf_iframe["src"]

                # Try embed
                elif soup.select_one("embed") and "src" in soup.select_one("embed").attrs:
                    pdf_url = soup.select_one("embed")["src"]

                # Try object
                elif soup.select_one("object") and "data" in soup.select_one("object").attrs:
                    pdf_url = soup.select_one("object")["data"]

                if pdf_url:
                    # Ensure PDF URL is absolute
                    if not pdf_url.startswith("http"):
                        pdf_url = (
                            f"https:{pdf_url}"
                            if pdf_url.startswith("//")
                            else f"{sci_hub_url}{pdf_url.lstrip('/')}"
                        )

                    pdf_response = session.get(pdf_url, headers=headers, timeout=15)

                    if pdf_response.status_code == 200:
                        content_type = pdf_response.headers.get("Content-Type", "").lower()
                        if content_type == "application/pdf" or pdf_url.endswith(".pdf"):
                            return pdf_response.content
        except Exception:
            continue

    # All mirrors failed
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
        sci_hub_mirrors = [
            "https://sci-hub.se",
            "https://sci-hub.st",
            "https://sci-hub.ru",
            "https://sci-hub.red",
            "https://sci-hub.box",
        ]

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


# ---------------------------------------------------------------------------
# 6. analyze_text_with_claude
# ---------------------------------------------------------------------------

def analyze_text_with_claude(
    material_name: str,
    extracted_texts: List[str],
    publications: List[Dict[str, Any]],
    claude_api_key: str,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Use the Claude API to analyse extracted texts and find Raman peak info.

    Constructs a detailed prompt, tries multiple Claude model variants in
    order of preference, and parses the structured JSON peak data from the
    response.

    Args:
        material_name: Name of the material being analysed.
        extracted_texts: List of text strings extracted from publications.
        publications: List of publication metadata dicts (must have 'citation').
        claude_api_key: Anthropic API key.

    Returns:
        tuple: (analysis_text: str, peaks_data: list[dict])
            - analysis_text: The full text response from Claude.
            - peaks_data: List of peak dicts with keys position, assignment,
              source, intensity.
    """
    if not extracted_texts:
        return "No text could be extracted from the publications.", []

    if not ANTHROPIC_AVAILABLE:
        logger.error("anthropic library is not installed -- cannot call Claude API")
        return "Error: anthropic library is not installed.", []

    # Create citations list
    citations = "\n".join(
        [f"{i+1}. {pub['citation']}" for i, pub in enumerate(publications)]
    )

    # Create a prompt for Claude
    prompt = f"""
You are a materials science research assistant specializing in Raman spectroscopy.

TASK: Analyze the following scientific texts and extract information about Raman peaks for {material_name}.

INSTRUCTIONS:
1. Identify all mentions of Raman peaks, bands, or modes associated with {material_name}
2. For each peak, extract:
   - Wavenumber (cm\u207b\u00b9)
   - Peak assignment (what molecular vibration or phonon mode it represents)
   - Intensity information (if available)
3. Compare data across different sources and note any consistencies or discrepancies
4. Present the information in a well-structured format
5. Cite the specific source number for each piece of information

SOURCES:
{citations}

TEXT CONTENT FROM SOURCES:

"""

    # Add the extracted texts, labeling each with its source number
    for i, text in enumerate(extracted_texts):
        if text.strip():
            truncated_text = text[:10000] if len(text) > 10000 else text
            prompt += f"\n\nSOURCE {i+1}:\n{truncated_text}\n"

    prompt += f"""
OUTPUT FORMAT:
1. Begin with a brief overview of {material_name} and its Raman spectroscopy characteristics
2. List all identified Raman peaks in a structured format with their assignments and citations
3. Note any variations or discrepancies found in the literature
4. Conclude with a summary of the most reliable/consistent peak assignments

IMPORTANT:
- Only include information that is directly supported by the provided texts. Cite source numbers for all information.
- MOST IMPORTANT: After your analysis, provide a structured JSON list of all identified Raman peaks in the following format:
```json
[
  {{
    "position": 1350.0,
    "assignment": "D band (defect-induced mode)",
    "source": 1,
    "intensity": "medium"
  }},
  {{
    "position": 1580.0,
    "assignment": "G band (graphitic mode)",
    "source": 2,
    "intensity": "strong"
  }}
]
```
Include this JSON at the end of your response under the heading "PEAK_DATA_JSON".
"""

    try:
        # Available Claude models to try in order of preference
        claude_models = [
            "claude-3-7-sonnet-20250219",
            "claude-3-5-sonnet-20241022",
            "claude-3-haiku-20240307",
        ]

        anthropic_client = Anthropic(api_key=claude_api_key)

        response = None
        last_error = None

        for model in claude_models:
            try:
                response = anthropic_client.messages.create(
                    model=model,
                    max_tokens=4000,
                    temperature=0.0,
                    system="You are a materials science expert specializing in spectroscopy data analysis.",
                    messages=[{"role": "user", "content": prompt}],
                )
                if response:
                    logger.info("Successfully used model: %s", model)
                    break
            except Exception as e:
                logger.warning("Error with model %s: %s", model, e)
                last_error = e

        if response:
            analysis_text = response.content[0].text

            # Try to extract the JSON data
            json_match = re.search(
                r"PEAK_DATA_JSON\s*```json\s*(.*?)\s*```",
                analysis_text,
                re.DOTALL,
            )

            if json_match:
                try:
                    peaks_data = json.loads(json_match.group(1))
                    return analysis_text, peaks_data
                except json.JSONDecodeError:
                    peaks_data = extract_raman_peaks_from_analysis(analysis_text)
                    return analysis_text, peaks_data
            else:
                peaks_data = extract_raman_peaks_from_analysis(analysis_text)
                return analysis_text, peaks_data
        else:
            raise Exception(f"All models failed. Last error: {last_error}")

    except Exception as e:
        logger.error("Error calling Claude API: %s", e)
        peaks_data = extract_raman_peaks_from_analysis(
            analysis_text if 'analysis_text' in locals() else ""
        )
        return f"Error analyzing texts: {str(e)}", peaks_data


# ---------------------------------------------------------------------------
# 7. extract_raman_peaks_from_analysis
# ---------------------------------------------------------------------------

def extract_raman_peaks_from_analysis(analysis_text: str) -> List[Dict[str, Any]]:
    """
    Extract Raman peak information from free-form analysis text.

    Uses regex patterns to locate wavenumber values expressed as
    ``<number> cm-1`` and, where possible, their assignments and intensity
    keywords.

    Args:
        analysis_text: The analysis text (typically from Claude).

    Returns:
        List of peak dicts with keys: position, assignment, source, intensity.
    """
    # Look for potential peak information in the text
    peak_pattern = r'(\d{2,4}(?:\.\d+)?)\s*cm[-\u2212]?1'
    assignment_pattern = r'(\d{2,4}(?:\.\d+)?)\s*cm[-\u2212]?1\s*[:\-\u2013]?\s*([^\.;,\n]+)'

    # First try to find peaks with assignments
    peaks: List[Dict[str, Any]] = []
    for match in re.finditer(assignment_pattern, analysis_text):
        position = float(match.group(1))
        assignment = match.group(2).strip()

        # Look for source references
        source_match = re.search(r'Source[s]?:?\s*(\d+)', assignment)
        source = int(source_match.group(1)) if source_match else None

        # Look for intensity descriptions
        intensity_keywords = ['strong', 'medium', 'weak', 'intense', 'broad', 'sharp']
        intensity = next((kw for kw in intensity_keywords if kw in assignment.lower()), None)

        peaks.append({
            'position': position,
            'assignment': assignment,
            'source': source,
            'intensity': intensity,
        })

    # If no peaks with assignments were found, try to just find numbers
    # that look like Raman shifts
    if not peaks:
        for match in re.finditer(peak_pattern, analysis_text):
            position = float(match.group(1))
            peaks.append({
                'position': position,
                'assignment': 'Unknown',
                'source': None,
                'intensity': None,
            })

    return peaks


# ---------------------------------------------------------------------------
# 8. run_literature_analysis
# ---------------------------------------------------------------------------

def run_literature_analysis(
    material_name: str,
    claude_api_key: str,
    brave_api_key: Optional[str] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Tuple[Optional[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Run the complete literature analysis workflow.

    Orchestrates:
      1. Searching for publications (Google Scholar + optionally Brave).
      2. Downloading and extracting text from found papers.
      3. Analysing the extracted texts with Claude.

    Args:
        material_name: Name of the material to search for.
        claude_api_key: Anthropic API key for Claude analysis.
        brave_api_key: Optional Brave Search API key.
        progress_callback: Optional callable ``(message: str, progress: float)``
            invoked at various stages.  *progress* is a float in [0, 1].

    Returns:
        tuple: (analysis_text, peaks, publications)
            - analysis_text: Full analysis string from Claude, or None.
            - peaks: List of peak dicts.
            - publications: List of publication metadata dicts that were
              successfully processed.
    """

    def _notify(message: str, progress: float = -1.0) -> None:
        """Helper to invoke the optional progress_callback."""
        logger.info(message)
        if progress_callback is not None:
            progress_callback(message, progress)

    search_query = f"{material_name} Raman spectroscopy peaks"

    publications: List[Dict[str, Any]] = []

    # -----------------------------------------------------------------
    # 1. SEARCH PHASE
    # -----------------------------------------------------------------
    _notify("Searching for scientific publications...", 0.0)

    # Try Google Scholar first
    try:
        _notify("Querying Google Scholar...", 0.05)
        scholar_results = search_google_scholar(search_query)
        if scholar_results:
            publications.extend(scholar_results)
            _notify(f"Found {len(scholar_results)} papers on Google Scholar", 0.15)
    except Exception as e:
        _notify(f"Google Scholar search failed: {str(e)}", 0.15)

    # Always try Brave Search as backup/supplement
    if brave_api_key:
        try:
            _notify("Querying Brave Search...", 0.20)
            brave_results = search_brave_search(search_query, brave_api_key, count=10)
            if brave_results:
                publications.extend(brave_results)
                _notify(f"Found {len(brave_results)} papers via Brave", 0.25)
        except Exception as e:
            _notify(f"Brave search failed: {str(e)}", 0.25)

    # If we have no publications at all, return early
    if not publications:
        _notify("Could not find publications automatically.", 0.25)
        return None, [], []

    # -----------------------------------------------------------------
    # 2. DOWNLOAD PHASE
    # -----------------------------------------------------------------
    _notify(
        f"Downloading and extracting text from {len(publications)} papers...",
        0.30,
    )
    extracted_texts: List[str] = []
    successful_publications: List[Dict[str, Any]] = []

    sci_hub_mirrors = [
        "https://sci-hub.se",
        "https://sci-hub.st",
        "https://sci-hub.ru",
        "https://sci-hub.red",
        "https://sci-hub.box",
    ]

    for i, pub in enumerate(publications):
        title = pub.get('title', 'Unknown paper')[:50] + "..."
        _notify(f"Processing: {title}", 0.30 + 0.40 * ((i + 1) / len(publications)))

        try:
            if pub.get('doi'):
                text = download_and_extract_pdf(
                    pub.get('url', ''), pub.get('doi'), sci_hub_mirrors
                )
            elif pub.get('url'):
                text = download_and_extract_pdf(pub.get('url', ''))
            else:
                text = ""

            if text:
                extracted_texts.append(text)
                successful_publications.append(pub)
        except Exception:
            pass  # Silently skip failed downloads

    if not extracted_texts:
        _notify("Could not extract text from any publications.", 0.70)
        return None, [], []

    # -----------------------------------------------------------------
    # 3. ANALYSIS PHASE
    # -----------------------------------------------------------------
    _notify("Analyzing extracted text with Claude...", 0.75)
    try:
        if not claude_api_key or len(claude_api_key.strip()) < 10:
            _notify("Invalid Claude API key.", 0.75)
            return None, [], successful_publications

        analysis, peaks = analyze_text_with_claude(
            material_name,
            extracted_texts,
            successful_publications,
            claude_api_key,
        )

        if not analysis or not peaks:
            _notify("Analysis did not produce peak information.", 0.95)
            return (
                f"No specific Raman peaks identified for {material_name}",
                [],
                successful_publications,
            )

        _notify("Literature analysis completed!", 1.0)
        return analysis, peaks, successful_publications

    except Exception as e:
        _notify(f"Claude API error: {str(e)}", 0.95)
        return f"Analysis error: {str(e)}", [], successful_publications
