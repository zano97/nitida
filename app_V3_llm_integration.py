import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import tempfile
from typing import Tuple, Dict, List, Any, Optional, Union
import json
import os
import requests
import re
import time
from io import BytesIO
import base64
import urllib.parse

# Import libraries needed for the LLM functionality - we'll handle missing imports gracefully
try:
    from scholarly import scholarly
    from PyPDF2 import PdfReader
    from bs4 import BeautifulSoup
    from anthropic import Anthropic
    LLM_IMPORTS_AVAILABLE = True
except ImportError:
    LLM_IMPORTS_AVAILABLE = False

# Set page configuration for wide layout
st.set_page_config(page_title="Advanced Raman Spectra Analysis", layout="wide")

# -------------------- Utility Functions --------------------

def lorentzian(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Lorentzian function for peak fitting."""
    return a / (1 + ((x - b) / c) ** 2) + d

def multi_lorentzian(x: np.ndarray, *params) -> np.ndarray:
    """Multiple Lorentzian peaks for deconvolution.
    
    Parameters:
        x: The x-values (Raman shift)
        params: Parameters in groups of 4 (amplitude, position, width, baseline)
                for each peak, plus a global baseline at the end
    
    Returns:
        Combined intensity from all peaks
    """
    num_peaks = (len(params) - 1) // 4
    baseline = params[-1]
    result = np.zeros_like(x) + baseline
    
    for i in range(num_peaks):
        a = params[i*4]     # amplitude
        b = params[i*4+1]   # position
        c = params[i*4+2]   # width
        d = params[i*4+3]   # individual baseline (can be 0)
        result += a / (1 + ((x - b) / c) ** 2) + d
    
    return result

def remove_cosmic_rays(raman_shift: np.ndarray, intensity: np.ndarray, threshold: float = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Remove cosmic rays from Raman spectrum."""
    median = np.median(intensity)
    diff = np.abs(intensity - median)
    mad = np.median(diff) if np.median(diff) != 0 else 1.0
    modified_z_score = 0.6745 * diff / mad
    mask = modified_z_score < threshold
    return raman_shift[mask], intensity[mask]

def detect_peaks(raman_shift: np.ndarray, intensity: np.ndarray, 
                prominence: float = 0.1, width: int = 3) -> List[Dict[str, float]]:
    """Detect peaks in a Raman spectrum.
    
    Args:
        raman_shift: Raman shift values
        intensity: Intensity values
        prominence: Minimum peak prominence (0-1 scale)
        width: Minimum peak width in data points
        
    Returns:
        List of peaks with position, height, and width
    """
    # Normalize intensity to 0-1 scale for prominence calculation
    intensity_range = np.max(intensity) - np.min(intensity)
    if intensity_range == 0:
        return []
    
    norm_intensity = (intensity - np.min(intensity)) / intensity_range
    
    # Find peaks
    peak_indices, properties = find_peaks(norm_intensity, prominence=prominence, width=width)
    
    # Get peak information
    peaks = []
    for i, idx in enumerate(peak_indices):
        pos = raman_shift[idx]
        height = intensity[idx]
        
        # Estimate width (in cm-1)
        width_val = 5.0  # Default width
        try:
            # Get width in indices
            width_indices = peak_widths(norm_intensity, [idx], rel_height=0.5)[0][0]
            # Convert to cm-1 (approximate)
            points_per_cm = len(raman_shift) / (raman_shift[-1] - raman_shift[0])
            width_val = width_indices / points_per_cm
        except:
            pass
        
        peaks.append({
            'position': pos,
            'height': height,
            'width': width_val
        })
    
    return peaks

def match_literature_peaks(detected_peaks: List[Dict[str, float]], 
                          literature_peaks: List[Dict[str, Any]], 
                          tolerance: float = 15.0) -> List[Dict[str, Any]]:
    """Match detected peaks with literature peaks.
    
    Args:
        detected_peaks: Peaks detected in the actual spectrum
        literature_peaks: Peaks reported in literature
        tolerance: Maximum difference in position (cm-1) for a match
        
    Returns:
        List of matched peaks with literature information
    """
    matched_peaks = []
    
    for lit_peak in literature_peaks:
        best_match = None
        min_diff = float('inf')
        
        lit_position = lit_peak.get('position', 0)
        
        for det_peak in detected_peaks:
            diff = abs(det_peak['position'] - lit_position)
            if diff < tolerance and diff < min_diff:
                min_diff = diff
                best_match = det_peak
        
        if best_match:
            matched_peak = {
                'position': best_match['position'],
                'literature_position': lit_position,
                'height': best_match['height'],
                'width': best_match['width'],
                'assignment': lit_peak.get('assignment', 'Unknown'),
                'source': lit_peak.get('source', None)
            }
            matched_peaks.append(matched_peak)
    
    return matched_peaks

def get_spectrum_from_point(data: pd.DataFrame, x: int, y: int) -> pd.DataFrame:
    """Get spectrum data for a specific point in the map."""
    point_data = data[(data['x'] == x) & (data['y'] == y)].sort_values('Raman_shift')
    return point_data

def get_spectrum_range(data: pd.DataFrame) -> Tuple[float, float]:
    """Get the range of Raman shifts in the data."""
    min_shift = data['Raman_shift'].min()
    max_shift = data['Raman_shift'].max()
    return min_shift, max_shift

# -------------------- Data Processing Functions --------------------

@st.cache_data
def process_standard_format(file_content: str, max_lines=None) -> pd.DataFrame:
    """Process standard format data from string content.
    
    Args:
        file_content: String content of the file
        max_lines: Maximum number of lines to process (for very large files)
    """
    data = []
    lines = file_content.split('\n')
    
    # Apply max_lines limit if provided
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
    
    for line in lines:
        if line.strip():
            try:
                values = line.strip().split('\t')
                if len(values) == 4:
                    data.append([float(val) for val in values])
            except ValueError:
                continue
    
    if not data:
        raise ValueError("No valid data could be parsed from the file. Check the file format.")
    
    return pd.DataFrame(data, columns=['x', 'y', 'Raman_shift', 'Intensity'])

@st.cache_data
def process_leuven_format(file_content: str, max_lines=None) -> pd.DataFrame:
    """Process Leuven format data from string content.
    
    Args:
        file_content: String content of the file
        max_lines: Maximum number of lines to process (for very large files)
    """
    data = []
    current_position = None
    
    for line in file_content.split('\n'):
        if "Frame" in line:
            position_str = line.split("Position")[1]
            parts = position_str.replace(":", "").replace(" ", "").replace("(","").replace(")","").strip().split(';')
            if len(parts) >= 2:
                try:
                    x = int(round(float(parts[0])))
                    y = int(round(float(parts[1])))
                    current_position = (x, y)
                except ValueError:
                    current_position = None
        elif line.strip() and current_position:
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    wavelength = float(parts[0])
                    intensity = float(parts[1])
                    data.append([current_position[0], current_position[1], wavelength, intensity])
                except ValueError:
                    continue
    
    return pd.DataFrame(data, columns=['x', 'y', 'Raman_shift', 'Intensity'])

def show_initial_spectrum(data: pd.DataFrame):
    """Show a sample spectrum from the middle of the map."""
    unique_x = data['x'].unique()
    unique_y = data['y'].unique()
    mid_x = unique_x[len(unique_x) // 2]
    mid_y = unique_y[len(unique_y) // 2]
    
    mid_spectrum = data[(data['x'] == mid_x) & (data['y'] == mid_y)].sort_values('Raman_shift')
    
    if not mid_spectrum.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=mid_spectrum['Raman_shift'],
            y=mid_spectrum['Intensity'],
            mode='lines',
            name='Sample Spectrum'
        ))
        fig.update_layout(
            title=f'Sample Spectrum at (x={mid_x}, y={mid_y})',
            xaxis_title='Raman Shift (cm^-1)',
            yaxis_title='Intensity',
            height=400
        )
        return mid_spectrum, fig
    
    return None, None

# -------------------- LLM Integration Functions --------------------

def search_google_scholar(query, num_results=5):
    """Search Google Scholar for a specific query and return publication information."""
    st.info(f"Searching Google Scholar for: {query}...")
    
    search_query = scholarly.search_pubs(query)
    results = []
    
    for i in range(min(num_results, 10)):  # Limit to max 10 to avoid rate limiting
        try:
            pub = next(search_query)
            
            # Extract relevant information
            pub_info = {
                'title': pub.get('bib', {}).get('title', 'No title'),
                'authors': pub.get('bib', {}).get('author', 'Unknown authors'),
                'year': pub.get('bib', {}).get('pub_year', 'Unknown year'),
                'url': pub.get('pub_url', None),
                'citation': f"{pub.get('bib', {}).get('author', 'Unknown')}, {pub.get('bib', {}).get('title', 'No title')}, {pub.get('bib', {}).get('pub_year', 'Unknown year')}"
            }
            
            # Try to extract DOI
            doi = None
            
            # Check if there's a DOI in the URL
            if pub_info['url']:
                doi_match = re.search(r'(10\.\d{4,}(?:\.\d+)*\/\S+)', pub_info['url'])
                if doi_match:
                    doi = doi_match.group(1)
            
            # Check if there's a DOI in the publication info
            if not doi and 'pub_url' in pub:
                doi_match = re.search(r'(10\.\d{4,}(?:\.\d+)*\/\S+)', pub.get('pub_url', ''))
                if doi_match:
                    doi = doi_match.group(1)
            
            # Add DOI to publication info
            pub_info['doi'] = doi
            
            # Add to results if we have a URL or DOI (we can work with either)
            if pub_info['url'] or pub_info['doi']:
                results.append(pub_info)
            
        except StopIteration:
            break
        except Exception as e:
            st.warning(f"Error retrieving publication: {e}")
            continue
    
    return results

def search_brave_search(query, brave_api_key, count=5):
    """Use Brave Search API to find relevant PDFs"""
    if not brave_api_key:
        return []
        
    encoded_query = urllib.parse.quote(query + " filetype:pdf Raman spectroscopy")
    url = f"https://api.search.brave.com/res/v1/web/search?q={encoded_query}&count={count}"
    
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": brave_api_key
    }
    
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()
        
        results = []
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
                    'citation': f"{item.get('title', 'Unknown Title')}, Retrieved from {item.get('url')}"
                })
        
        return results
    
    except Exception as e:
        st.warning(f"Error searching Brave: {e}")
        return []

def download_from_scihub(doi, sci_hub_mirrors):
    """Download a paper from Sci-Hub using its DOI."""
    # Clean the DOI - remove any trailing punctuation or spaces
    doi = doi.strip().rstrip('.,;')
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": "https://scholar.google.com/"
    }
    
    # Try each Sci-Hub mirror
    for sci_hub_url in sci_hub_mirrors:
        try:
            # Construct the Sci-Hub URL for the DOI
            request_url = f"{sci_hub_url}/{doi}"
            st.info(f"Trying Sci-Hub mirror: {request_url}")

            # Send GET request with redirect following
            session = requests.Session()
            response = session.get(request_url, headers=headers, allow_redirects=True, timeout=30)
            
            # If we get an error status, try next mirror
            if response.status_code != 200:
                continue

            # Check if the response is already a PDF
            if "application/pdf" in response.headers.get("Content-Type", ""):
                return response.content
            else:
                # Parse HTML for PDF link
                soup = BeautifulSoup(response.text, "html.parser")
                
                # Try multiple methods to find PDF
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
                
                # If we found a PDF URL
                if pdf_url:
                    # Ensure PDF URL is absolute
                    if not pdf_url.startswith("http"):
                        pdf_url = f"https:{pdf_url}" if pdf_url.startswith("//") else f"{sci_hub_url}{pdf_url.lstrip('/')}"
                    
                    # Download the PDF
                    pdf_response = session.get(pdf_url, headers=headers, timeout=30)
                    
                    if pdf_response.status_code == 200:
                        # Check if it's actually a PDF
                        if pdf_response.headers.get("Content-Type", "").lower() == "application/pdf" or pdf_url.endswith(".pdf"):
                            return pdf_response.content
        except Exception:
            continue
    
    # If all mirrors failed
    return None

def extract_text_from_pdf(pdf_content):
    """Extract text from PDF content"""
    try:
        # Create a PDF reader object
        pdf_file = BytesIO(pdf_content)
        pdf_reader = PdfReader(pdf_file)
        
        # Extract text from each page
        text = ""
        for page_num in range(len(pdf_reader.pages)):
            text += pdf_reader.pages[page_num].extract_text() + "\n"
        
        # Limit text length to avoid token limits
        if len(text) > 50000:
            text = text[:50000] + "...[text truncated due to length]"
        
        return text
    except Exception as e:
        st.warning(f"Error extracting text from PDF: {e}")
        return ""

def download_and_extract_pdf(url, doi=None, sci_hub_mirrors=None):
    """Download a PDF from a URL or DOI and extract its text content"""
    if sci_hub_mirrors is None:
        sci_hub_mirrors = [
            "https://sci-hub.se",
            "https://sci-hub.st",
            "https://sci-hub.ru",
            "https://sci-hub.red",
            "https://sci-hub.box"
        ]
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": "https://scholar.google.com/"
    }
    
    # First, if we have a DOI, try Sci-Hub
    if doi:
        st.info(f"Attempting to download paper with DOI: {doi} via Sci-Hub")
        pdf_content = download_from_scihub(doi, sci_hub_mirrors)
        if pdf_content:
            return extract_text_from_pdf(pdf_content)
    
    # If no DOI or Sci-Hub failed, try direct download
    try:
        st.info(f"Downloading PDF from direct URL: {url}...")
        
        # For academic sites that may require session cookies
        session = requests.Session()
        response = session.get(url, headers=headers, timeout=30, allow_redirects=True)
        
        # Check if response is successful
        if response.status_code == 200:
            # Check if the response is actually a PDF
            if "application/pdf" in response.headers.get("Content-Type", ""):
                return extract_text_from_pdf(response.content)
            else:
                # Try to extract text from HTML
                soup = BeautifulSoup(response.content, 'html.parser')
                text = soup.get_text(separator='\n', strip=True)
                return text[:50000] if len(text) > 50000 else text
                
    except Exception as e:
        st.warning(f"Error downloading or processing document: {e}")
        
    return ""

def analyze_text_with_claude(material_name, extracted_texts, publications, claude_api_key):
    """Use Claude API to analyze extracted texts and find Raman peak information"""
    if not extracted_texts:
        return "No text could be extracted from the publications.", []
    
    # Create citations list
    citations = "\n".join([f"{i+1}. {pub['citation']}" for i, pub in enumerate(publications)])
    
    # Create a prompt for Claude
    prompt = f"""
You are a materials science research assistant specializing in Raman spectroscopy.

TASK: Analyze the following scientific texts and extract information about Raman peaks for {material_name}.

INSTRUCTIONS:
1. Identify all mentions of Raman peaks, bands, or modes associated with {material_name}
2. For each peak, extract:
   - Wavenumber (cm⁻¹)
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
        if text.strip():  # Only add non-empty texts
            # Add a truncated version of the text to stay within token limits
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
        # Call Claude API
        st.info("Analyzing texts with Claude API...")
        
        # Available Claude models to try in order of preference
        claude_models = [
            "claude-3-7-sonnet-20250219",
            "claude-3-5-sonnet-20241022", 
            "claude-3-haiku-20240307"
        ]
        
        anthropic_client = Anthropic(api_key=claude_api_key)
        
        response = None
        last_error = None
        
        # Try each model until one works
        for model in claude_models:
            try:
                response = anthropic_client.messages.create(
                    model=model,
                    max_tokens=4000,
                    temperature=0.0,
                    system="You are a materials science expert specializing in spectroscopy data analysis.",
                    messages=[
                        {"role": "user", "content": prompt}
                    ]
                )
                # If successful, break the loop
                if response:
                    st.success(f"Successfully used model: {model}")
                    break
            except Exception as e:
                st.warning(f"Error with model {model}: {e}")
                last_error = e
        
        # If we got a response, return it
        if response:
            analysis_text = response.content[0].text
            
            # Try to extract the JSON data
            json_match = re.search(r"PEAK_DATA_JSON\s*```json\s*(.*?)\s*```", analysis_text, re.DOTALL)
            
            if json_match:
                try:
                    peaks_data = json.loads(json_match.group(1))
                    return analysis_text, peaks_data
                except json.JSONDecodeError:
                    # Fallback to manual extraction
                    peaks_data = extract_raman_peaks_from_analysis(analysis_text)
                    return analysis_text, peaks_data
            else:
                # Manual extraction as fallback
                peaks_data = extract_raman_peaks_from_analysis(analysis_text)
                return analysis_text, peaks_data
        else:
            raise Exception(f"All models failed. Last error: {last_error}")
    
    except Exception as e:
        st.error(f"Error calling Claude API: {e}")
        # Try manual extraction as last resort
        peaks_data = extract_raman_peaks_from_analysis(analysis_text if 'analysis_text' in locals() else "")
        return f"Error analyzing texts: {str(e)}", peaks_data

def extract_raman_peaks_from_analysis(analysis_text):
    """Extract Raman peak information from the analysis text."""
    # Look for potential peak information in the text
    peak_pattern = r'(\d{2,4}(?:\.\d+)?)\s*cm[-−]?1'
    assignment_pattern = r'(\d{2,4}(?:\.\d+)?)\s*cm[-−]?1\s*[:\-–]?\s*([^\.;,\n]+)'
    
    # First try to find peaks with assignments
    peaks = []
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
            'intensity': intensity
        })
    
    # If no peaks with assignments were found, try to just find numbers that look like Raman shifts
    if not peaks:
        for match in re.finditer(peak_pattern, analysis_text):
            position = float(match.group(1))
            peaks.append({
                'position': position,
                'assignment': 'Unknown',
                'source': None,
                'intensity': None
            })
    
    return peaks

def run_literature_analysis(material_name, claude_api_key, brave_api_key=None):
    """Run the complete literature analysis workflow."""
    search_query = f"{material_name} Raman spectroscopy peaks"
    
    with st.spinner("Searching for scientific literature..."):
        # Search for publications
        publications = search_google_scholar(search_query)
        
        # If Scholar search fails or returns too few results, try Brave Search
        if len(publications) < 3 and brave_api_key:
            st.info("Limited results from Google Scholar, trying Brave Search...")
            brave_results = search_brave_search(search_query, brave_api_key)
            publications.extend(brave_results)
        
        if not publications:
            st.error("No publications found. Please try a different material or search term.")
            return None, [], []
        
        st.success(f"Found {len(publications)} relevant publications.")
    
    with st.spinner("Downloading and analyzing papers..."):
        # Extract text from publications
        extracted_texts = []
        successful_publications = []
        
        # Sci-Hub mirrors
        sci_hub_mirrors = [
            "https://sci-hub.se",
            "https://sci-hub.st",
            "https://sci-hub.ru",
            "https://sci-hub.red",
            "https://sci-hub.box"
        ]
        
        # Process each publication
        progress_bar = st.progress(0)
        for i, pub in enumerate(publications):
            if pub.get('doi'):
                # If we have a DOI, prioritize using it with Sci-Hub
                text = download_and_extract_pdf(pub.get('url', ''), pub.get('doi'), sci_hub_mirrors)
            elif pub.get('url'):
                # Otherwise use the URL
                text = download_and_extract_pdf(pub.get('url', ''))
            else:
                text = ""
                
            if text:
                extracted_texts.append(text)
                successful_publications.append(pub)
                st.info(f"Successfully extracted text from: {pub['title']}")
            else:
                st.warning(f"Could not extract text from: {pub['title']}")
            
            # Update progress
            progress_bar.progress((i + 1) / len(publications))
        
        if not extracted_texts:
            st.error("Could not extract text from any publications. Please try again.")
            return None, [], []
    
    with st.spinner("Analyzing extracted text with Claude API..."):
        # Analyze with Claude
        analysis, peaks = analyze_text_with_claude(material_name, extracted_texts, successful_publications, claude_api_key)
        
        return analysis, peaks, successful_publications

# -------------------- Enhanced Peak Fitting Functions --------------------

def guess_initial_parameters(raman_shift, intensity, literature_peaks, shift_range=None):
    """Guess initial parameters for peak fitting based on literature data."""
    # First detect peaks in the actual spectrum
    detected_peaks = detect_peaks(raman_shift, intensity)
    
    # Filter literature peaks based on the available spectrum range
    if shift_range:
        min_shift, max_shift = shift_range
        filtered_lit_peaks = [
            peak for peak in literature_peaks 
            if min_shift <= peak['position'] <= max_shift
        ]
    else:
        min_shift, max_shift = np.min(raman_shift), np.max(raman_shift)
        filtered_lit_peaks = [
            peak for peak in literature_peaks 
            if min_shift <= peak['position'] <= max_shift
        ]
    
    # If no literature peaks in range, use detected peaks
    if not filtered_lit_peaks:
        params = []
        for peak in detected_peaks:
            # Add parameters for this peak (amplitude, position, width, individual baseline)
            params.extend([peak['height'], peak['position'], peak['width'] / 2, 0])
        # Add global baseline
        params.append(np.min(intensity))
        return params, len(detected_peaks)
    
    # If we have literature peaks, try to match them with detected peaks
    matched_peaks = match_literature_peaks(detected_peaks, filtered_lit_peaks)
    
    # If matches were found, use them
    if matched_peaks:
        params = []
        for peak in matched_peaks:
            # Add parameters for this peak (amplitude, position, width, individual baseline)
            params.extend([peak['height'], peak['position'], peak['width'] / 2, 0])
        # Add global baseline
        params.append(np.min(intensity))
        return params, len(matched_peaks)
    
    # If no matches, use literature peaks directly with estimated amplitudes
    baseline = np.min(intensity)
    max_intensity = np.max(intensity) - baseline
    
    params = []
    for peak in filtered_lit_peaks:
        # Estimate amplitude based on intensity descriptor
        if peak.get('intensity'):
            intensity_factor = {
                'strong': 0.8,
                'medium': 0.5,
                'weak': 0.3,
                'intense': 1.0,
                'sharp': 0.7,
                'broad': 0.4
            }.get(peak['intensity'].lower(), 0.5)
        else:
            intensity_factor = 0.5
            
        amplitude = max_intensity * intensity_factor
        width = 5.0  # Default width
        
        # Add parameters for this peak (amplitude, position, width, individual baseline)
        params.extend([amplitude, peak['position'], width, 0])
    
    # Add global baseline
    params.append(baseline)
    
    return params, len(filtered_lit_peaks)

def fit_multi_peaks(raman_shift, intensity, initial_params, num_peaks):
    """Fit multiple Lorentzian peaks to a spectrum."""
    try:
        # Set bounds to prevent negative amplitudes and unreasonable widths
        bounds_low = []
        bounds_high = []
        
        for i in range(num_peaks):
            # Amplitude: non-negative
            bounds_low.append(0)
            bounds_high.append(np.inf)
            
            # Position: within 300 cm-1 of initial guess
            bounds_low.append(initial_params[i*4 + 1] - 100)
            bounds_high.append(initial_params[i*4 + 1] + 100)
            
            # Width: between 0.1 and 100
            bounds_low.append(0.1)
            bounds_high.append(100)
            
            # Individual baseline: can be 0
            bounds_low.append(0)
            bounds_high.append(np.inf)
        
        # Global baseline: non-negative
        bounds_low.append(0)
        bounds_high.append(np.inf)
        
        # Perform the fit
        popt, pcov = curve_fit(
            multi_lorentzian, 
            raman_shift, 
            intensity, 
            p0=initial_params,
            bounds=(bounds_low, bounds_high),
            maxfev=10000
        )
        
        # Extract peak information
        peaks = []
        for i in range(num_peaks):
            amplitude = popt[i*4]
            position = popt[i*4 + 1]
            width = popt[i*4 + 2]
            fwhm = 2 * abs(width)
            
            peaks.append({
                'amplitude': amplitude,
                'position': position,
                'width': width,
                'fwhm': fwhm
            })
        
        baseline = popt[-1]
        
        return popt, {'peaks': peaks, 'baseline': baseline}
    
    except Exception as e:
        st.warning(f"Error during peak fitting: {e}")
        return initial_params, {'peaks': [], 'baseline': 0}

def generate_peak_components(raman_shift, popt, num_peaks):
    """Generate individual peak components for visualization."""
    # Verify we have enough parameters for the requested number of peaks
    required_params = num_peaks * 4 + 1  # 4 params per peak + baseline
    
    # If we don't have enough parameters, adjust the number of peaks
    if len(popt) < required_params:
        actual_num_peaks = (len(popt) - 1) // 4
        if actual_num_peaks < 1:
            # Not enough parameters for even one peak
            return [{
                'x': raman_shift,
                'y': np.zeros_like(raman_shift),
                'amplitude': 0,
                'position': 0,
                'width': 0,
                'fwhm': 0,
                'baseline': 0
            }]
        
        # Adjust num_peaks to match available parameters
        num_peaks = actual_num_peaks
        st.warning(f"Insufficient parameters for {num_peaks} peaks. Using {actual_num_peaks} peaks instead.")
    
    baseline = popt[-1]
    components = []
    
    for i in range(num_peaks):
        a = popt[i*4]     # amplitude
        b = popt[i*4+1]   # position
        c = popt[i*4+2]   # width
        d = popt[i*4+3]   # individual baseline
        
        # Generate this peak's contribution
        y = a / (1 + ((raman_shift - b) / c) ** 2) + d
        components.append({
            'x': raman_shift,
            'y': y,
            'amplitude': a,
            'position': b,
            'width': c,
            'fwhm': 2 * abs(c),
            'baseline': d
        })
    
    # Add the global baseline
    components.append({
        'x': raman_shift,
        'y': np.ones_like(raman_shift) * baseline,
        'baseline': baseline
    })
    
    return components

def show_fit_plot(point_data, popt, num_peaks, peak_assignments=None):
    """Show fitting results for a specific point with deconvolution."""
    raman_shift = point_data['Raman_shift'].values
    intensity = point_data['Intensity'].values
    
    # Calculate the fit curve
    y_fit = multi_lorentzian(raman_shift, *popt)
    
    # Get individual peak components
    components = generate_peak_components(raman_shift, popt, num_peaks)
    
    # Create the plot
    fig = go.Figure()
    
    # Add original data
    fig.add_trace(go.Scatter(
        x=raman_shift, 
        y=intensity, 
        mode='markers', 
        name='Data',
        marker=dict(size=4, color='black')
    ))
    
    # Add total fit
    fig.add_trace(go.Scatter(
        x=raman_shift, 
        y=y_fit, 
        mode='lines', 
        name='Total Fit',
        line=dict(color='red', width=2)
    ))
    
    # Add individual peak components
    colors = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow']
    for i, component in enumerate(components[:-1]):  # Exclude the baseline
        peak_name = f"Peak {i+1}"
        if peak_assignments and i < len(peak_assignments):
            peak_name = f"Peak {i+1}: {peak_assignments[i]}"
            
        fig.add_trace(go.Scatter(
            x=component['x'], 
            y=component['y'], 
            mode='lines', 
            name=peak_name,
            line=dict(color=colors[i % len(colors)], width=1, dash='dash')
        ))
    
    # Add baseline
    fig.add_trace(go.Scatter(
        x=components[-1]['x'], 
        y=components[-1]['y'], 
        mode='lines', 
        name='Baseline',
        line=dict(color='gray', width=1, dash='dot')
    ))
    
    # Update layout
    fig.update_layout(
        title="Peak Deconvolution",
        xaxis_title="Raman Shift (cm⁻¹)",
        yaxis_title="Intensity",
        height=400,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    return fig, components

# -------------------- Analysis Functions for Mapping --------------------

@st.cache_data
def analyze_multi_peak_map(data, peak_params, num_peaks, _progress_callback=None):
    """Analyze a map using multi-peak fitting."""
    results_list = []
    total_points = len(data.groupby(['x', 'y']))
    
    for i, ((x, y), group) in enumerate(data.groupby(['x', 'y'])):
        try:
            # Get spectrum at this point
            point_data = group.sort_values('Raman_shift')
            raman_shift = point_data['Raman_shift'].values
            intensity = point_data['Intensity'].values
            
            # Remove cosmic rays
            raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
            
            # Fit the peaks
            popt, _ = curve_fit(
                multi_lorentzian, 
                raman_shift, 
                intensity, 
                p0=peak_params,
                maxfev=10000
            )
            
            # Extract peak information
            peak_info = {}
            for j in range(num_peaks):
                amplitude = popt[j*4]
                position = popt[j*4+1]
                width = popt[j*4+2]
                fwhm = 2 * abs(width)
                
                # Add to peak info dictionary
                peak_info[f'peak{j+1}_pos'] = position
                peak_info[f'peak{j+1}_amp'] = amplitude
                peak_info[f'peak{j+1}_fwhm'] = fwhm
            
            # Add position and ratio information
            result = {'x': x, 'y': y, **peak_info}
            
            # Calculate ratios between peaks if multiple peaks
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        ratio_key = f'ratio_p{j+1}_p{k+1}'
                        result[ratio_key] = popt[j*4] / popt[k*4]  # amplitude ratio
            
            results_list.append(result)
            
            # Update progress
            if _progress_callback and i % max(1, total_points // 20) == 0:
                _progress_callback(i / total_points)
                
        except Exception as e:
            # Add NaN values for failed fits
            peak_info = {}
            for j in range(num_peaks):
                peak_info[f'peak{j+1}_pos'] = np.nan
                peak_info[f'peak{j+1}_amp'] = np.nan
                peak_info[f'peak{j+1}_fwhm'] = np.nan
            
            result = {'x': x, 'y': y, **peak_info}
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        result[f'ratio_p{j+1}_p{k+1}'] = np.nan
                        
            results_list.append(result)
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results_list)
    
    # Create pivot tables for each measurement
    pivot_tables = {}
    for col in results_df.columns:
        if col not in ['x', 'y']:
            pivot_tables[col] = results_df.pivot(index='y', columns='x', values=col)
    
    return pivot_tables

def analyze_peak_map(data, peak_params, num_peaks, progress_bar=None):
    """Wrapper function for map analysis that shows a progress bar."""
    def update_progress(progress):
        if progress_bar:
            progress_bar.progress(progress)
    
    with st.spinner("Processing Raman map..."):
        if progress_bar:
            progress_bar.progress(0)
        
        results = analyze_multi_peak_map(data, peak_params, num_peaks, _progress_callback=update_progress)
        
        if progress_bar:
            progress_bar.progress(1.0)
        
        return results

# -------------------- Main Application --------------------

def main():
    st.title("Advanced Raman Spectra Analysis with AI Integration")
    
    # Initialize session states
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'literature_analysis' not in st.session_state:
        st.session_state.literature_analysis = None
    if 'literature_peaks' not in st.session_state:
        st.session_state.literature_peaks = []
    if 'publications' not in st.session_state:
        st.session_state.publications = []
    if 'fit_params' not in st.session_state:
        st.session_state.fit_params = None
    if 'num_peaks' not in st.session_state:
        st.session_state.num_peaks = 0
    if 'map_results' not in st.session_state:
        st.session_state.map_results = None
    if 'api_keys_set' not in st.session_state:
        st.session_state.api_keys_set = False
    
    # Display warning about file size limitations
    st.info("""
    ℹ️ **Note on large files**: 
    - For files larger than 200MB, use the 'Use file path' option instead of uploading
    - You can downsample large maps to improve performance
    - The application will process files in chunks to manage memory usage
    """)
    
    # Add example file path format info based on OS
    if os.name == 'nt':  # Windows
        st.caption("Windows file path example: C:\\Users\\username\\Documents\\raman_data.txt")
    else:  # Unix-like
        st.caption("Unix file path example: /home/username/raman_data.txt")
    
    # Sidebar for settings and API keys
    with st.sidebar:
        st.header("Settings")
        
        use_llm = st.checkbox("Use AI Literature Search", value=True)
        
        if use_llm:
            st.subheader("API Keys")
            
            # Store API keys in session state
            if 'claude_api_key' not in st.session_state:
                st.session_state.claude_api_key = ""
            if 'brave_api_key' not in st.session_state:
                st.session_state.brave_api_key = ""
            
            # Input fields for API keys
            claude_api_key = st.text_input("Claude API Key", 
                                         value=st.session_state.claude_api_key,
                                         type="password")
            brave_api_key = st.text_input("Brave Search API Key (optional)", 
                                        value=st.session_state.brave_api_key,
                                        type="password")
            
            if st.button("Save API Keys"):
                st.session_state.claude_api_key = claude_api_key
                st.session_state.brave_api_key = brave_api_key
                st.session_state.api_keys_set = True
                st.success("API keys saved successfully!")
            
            # Check if required libraries are installed
            if not LLM_IMPORTS_AVAILABLE:
                st.error("""
                Required libraries for AI integration are not installed. Please install:
                
                ```
                pip install anthropic requests scholarly PyPDF2 beautifulsoup4
                ```
                """)
        
        st.subheader("File Format")
        data_format = st.selectbox("Select data format", ["Standard", "Leuven"])
        
        st.subheader("Visualization")
        st.write("Show sample spectrum at coordinates:")
        viz_col1, viz_col2 = st.columns(2)
        with viz_col1:
            x_pos = st.number_input("X Position", min_value=0, step=1, key="viz_x")
        with viz_col2:
            y_pos = st.number_input("Y Position", min_value=0, step=1, key="viz_y")
            
        if st.button("Show Spectrum") and st.session_state.data is not None:
            point_data = get_spectrum_from_point(st.session_state.data, x_pos, y_pos)
            if not point_data.empty:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=point_data['Raman_shift'],
                    y=point_data['Intensity'],
                    mode='lines',
                    name='Spectrum'
                ))
                fig.update_layout(
                    title=f"Spectrum at (x={x_pos}, y={y_pos})",
                    xaxis_title="Raman Shift (cm^-1)",
                    yaxis_title="Intensity",
                    height=300
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No data found at selected position")
    
    # Main panel - File input options (upload or path) and material input
    file_input_container = st.container()
    
    with file_input_container:
        st.subheader("Data Input")
        input_method = st.radio("Select input method:", ["Upload file (max 200MB)", "Use file path (for larger files)"])
        
        col1, col2 = st.columns([3, 1])
        
        if input_method == "Upload file (max 200MB)":
            with col1:
                uploaded_file = st.file_uploader("Upload Raman spectra file", type=["txt", "csv", "dat"])
                file_path = None
        else:
            with col1:
                file_path = st.text_input("Enter full path to Raman spectra file")
                uploaded_file = None
                
                # Add a checkbox for file validation
                validate_file = st.checkbox("Validate file existence", value=True)
                if validate_file and file_path:
                    if not os.path.exists(file_path):
                        st.error(f"File not found: {file_path}")
                    elif os.path.getsize(file_path) > 1024*1024*1000:  # 1GB warning
                        st.warning(f"File is very large ({os.path.getsize(file_path)/1024/1024:.1f} MB). Processing may take a long time.")
                    else:
                        st.success(f"File found: {os.path.getsize(file_path)/1024/1024:.1f} MB")
        
        with col2:
            material_name = st.text_input("Material name (for literature search)")
    
    # Define a function to safely read large files in chunks
    def read_large_file(file_path):
        # Read in chunks to handle large files
        try:
            with open(file_path, 'r') as f:
                chunk_size = 1024 * 1024  # 1MB chunks
                content = ""
                while True:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        break
                    content += chunk
                return content
        except UnicodeDecodeError:
            # Try with different encoding if UTF-8 fails
            with open(file_path, 'r', encoding='latin-1') as f:
                chunk_size = 1024 * 1024  # 1MB chunks
                content = ""
                while True:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        break
                    content += chunk
                return content
    
    # Add options for very large files
    if input_method == "Use file path (for larger files)":
        with st.expander("Advanced Options for Large Files"):
            downsample = st.checkbox("Downsample map for faster processing", value=False)
            if downsample:
                downsample_factor = st.slider("Downsample factor", min_value=2, max_value=10, value=2, 
                                             help="Higher values reduce file size more but lose detail")
            
            limit_points = st.checkbox("Limit number of points to process", value=False)
            if limit_points:
                max_points = st.number_input("Maximum number of points (thousands)", 
                                           min_value=10, max_value=1000, value=100) * 1000
    
    # Process the file (uploaded or from path)
    if uploaded_file is not None or (file_path and os.path.exists(file_path)):
        with st.spinner("Processing file..."):
            try:
                # Read file content - from upload or file path
                if uploaded_file is not None:
                    file_content = uploaded_file.getvalue().decode('utf-8')
                else:  # file_path
                    st.info(f"Reading file from: {file_path}")
                    file_content = read_large_file(file_path)
                
                # Apply downsampling for large files if selected
                if input_method == "Use file path (for larger files)" and downsample and 'downsample_factor' in locals():
                    st.info(f"Downsampling data with factor {downsample_factor}")
                    file_content_lines = file_content.split('\n')
                    # Keep header lines (detect them based on format)
                    if data_format == "Leuven":
                        # Keep lines that include "Frame" and downsample the rest
                        header_lines = [line for line in file_content_lines if "Frame" in line]
                        data_lines = [line for line in file_content_lines if "Frame" not in line]
                        # Downsample data lines
                        downsampled_data_lines = data_lines[::downsample_factor]
                        # Reconstruct file content
                        file_content = '\n'.join(header_lines + downsampled_data_lines)
                    else:  # Standard format
                        file_content = '\n'.join(file_content_lines[::downsample_factor])
                
                # Process based on selected format
                if data_format == "Leuven":
                    data = process_leuven_format(file_content)
                else:
                    data = process_standard_format(file_content)
                
                # Apply point limit if selected
                if input_method == "Use file path (for larger files)" and limit_points and 'max_points' in locals():
                    if len(data) > max_points:
                        st.warning(f"Limiting data from {len(data)} to {max_points} points")
                        data = data.sample(max_points, random_state=42)
                
                # Store in session state
                st.session_state.data = data
                
                # Print data stats
                st.info(f"Loaded data with {len(data)} points, {len(data['x'].unique())} x {len(data['y'].unique())} map size, " + 
                        f"Raman shift range: {data['Raman_shift'].min():.1f} - {data['Raman_shift'].max():.1f} cm⁻¹")
                
                # Display initial spectrum
                sample_spectrum, sample_fig = show_initial_spectrum(data)
                if sample_spectrum is not None:
                    st.plotly_chart(sample_fig, use_container_width=True)
                    
                    # Get the range of the spectrum
                    min_shift, max_shift = get_spectrum_range(data)
                    st.info(f"Spectrum range: {min_shift:.1f} - {max_shift:.1f} cm⁻¹")
                    
                    # Run literature analysis if AI is enabled and material name is provided
                    if use_llm and material_name and st.session_state.api_keys_set:
                        if st.button("Run Literature Analysis"):
                            analysis, peaks, publications = run_literature_analysis(
                                material_name,
                                st.session_state.claude_api_key,
                                st.session_state.brave_api_key
                            )
                            
                            if analysis:
                                st.session_state.literature_analysis = analysis
                                st.session_state.literature_peaks = peaks
                                st.session_state.publications = publications
                    
                    # If we have literature data, show it
                    if st.session_state.literature_analysis:
                        with st.expander("Literature Analysis Results", expanded=True):
                            st.markdown(st.session_state.literature_analysis)
                            
                            st.subheader("Detected Peaks from Literature")
                            peaks_df = pd.DataFrame(st.session_state.literature_peaks)
                            st.dataframe(peaks_df)
                            
                            st.subheader("Sources")
                            for i, pub in enumerate(st.session_state.publications):
                                st.write(f"{i+1}. {pub['citation']}")
                
                # Create tabs for different analyses
                tab1, tab2, tab3 = st.tabs(["Peak Fitting", "Map Analysis", "Advanced Visualization"])
                
                # Tab 1: Peak Fitting
                with tab1:
                    st.subheader("Peak Fitting and Deconvolution")
                    
                    # Initialize peak fitting
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        manual_mode = st.checkbox("Manual Peak Selection", value=False)
                        
                        if manual_mode:
                            # Manual peak selection
                            num_peaks = st.number_input("Number of Peaks", min_value=1, max_value=10, value=2)
                            
                            # Initialize parameters for each peak
                            peak_params = []
                            for i in range(num_peaks):
                                st.write(f"Peak {i+1}")
                                amp = st.number_input(f"Amplitude {i+1}", value=float(np.max(sample_spectrum['Intensity']) * 0.8), key=f"amp_{i}")
                                pos = st.number_input(f"Position {i+1}", value=float(min_shift + (max_shift-min_shift)/(num_peaks+1)*(i+1)), key=f"pos_{i}")
                                width = st.number_input(f"Width {i+1}", value=5.0, key=f"width_{i}")
                                
                                # Add parameters for this peak
                                peak_params.extend([amp, pos, width, 0])
                            
                            # Add global baseline
                            baseline = st.number_input("Baseline", value=float(np.min(sample_spectrum['Intensity'])))
                            peak_params.append(baseline)
                            
                        else:
                            # Automatic peak detection based on literature
                            if st.session_state.literature_peaks:
                                # Filter literature peaks based on spectrum range
                                filtered_peaks = [p for p in st.session_state.literature_peaks 
                                                 if min_shift <= p['position'] <= max_shift]
                                
                                st.write(f"Found {len(filtered_peaks)} peaks in literature within spectrum range")
                                
                                # Select which peaks to use
                                selected_peaks = []
                                for i, peak in enumerate(filtered_peaks):
                                    if st.checkbox(f"{peak['position']} cm⁻¹: {peak.get('assignment', 'Unknown')}", value=True, key=f"lit_peak_{i}"):
                                        selected_peaks.append(peak)
                                
                                num_peaks = len(selected_peaks)
                                if num_peaks > 0:
                                    # Get initial parameters
                                    peak_params, _ = guess_initial_parameters(
                                        sample_spectrum['Raman_shift'].values,
                                        sample_spectrum['Intensity'].values,
                                        selected_peaks
                                    )
                            else:
                                # Automatic peak detection from spectrum
                                detected_peaks = detect_peaks(
                                    sample_spectrum['Raman_shift'].values,
                                    sample_spectrum['Intensity'].values
                                )
                                
                                st.write(f"Detected {len(detected_peaks)} peaks in spectrum")
                                
                                # Select which peaks to use
                                selected_peaks = []
                                for i, peak in enumerate(detected_peaks):
                                    if st.checkbox(f"{peak['position']:.1f} cm⁻¹", value=True, key=f"det_peak_{i}"):
                                        selected_peaks.append(peak)
                                
                                num_peaks = len(selected_peaks)
                                if num_peaks > 0:
                                    # Generate parameters
                                    peak_params = []
                                    for peak in selected_peaks:
                                        peak_params.extend([peak['height'], peak['position'], peak['width'] / 2, 0])
                                    peak_params.append(np.min(sample_spectrum['Intensity']))
                        
                        if num_peaks > 0 and st.button("Fit Peaks"):
                            # Fit the peaks
                            popt, fit_info = fit_multi_peaks(
                                sample_spectrum['Raman_shift'].values,
                                sample_spectrum['Intensity'].values,
                                peak_params,
                                num_peaks
                            )
                            
                            # Store the parameters and settings
                            st.session_state.fit_params = popt
                            st.session_state.num_peaks = num_peaks
                            
                            # Print fit results
                            st.info("Fit completed successfully")
                    
                    with col2:
                        # Show fit results
                        if st.session_state.fit_params is not None and st.session_state.num_peaks > 0:
                            # Get peak assignments if available
                            peak_assignments = None
                            if st.session_state.literature_peaks and not manual_mode:
                                peak_assignments = [
                                    p.get('assignment', 'Unknown') 
                                    for p in st.session_state.literature_peaks[:st.session_state.num_peaks]
                                ]
                            
                            # Show the fit plot
                            fit_fig, components = show_fit_plot(
                                sample_spectrum, 
                                st.session_state.fit_params, 
                                st.session_state.num_peaks,
                                peak_assignments
                            )
                            
                            st.plotly_chart(fit_fig, use_container_width=True)
                            
                            # Show fit parameters
                            st.subheader("Fit Results")
                            
                            # Create a table of results
                            results_data = []
                            for i in range(st.session_state.num_peaks):
                                # Make sure we have enough components and that the component has the required keys
                                if i < len(components):
                                    component = components[i]
                                    row = {
                                        'Peak': i+1,
                                        'Position (cm⁻¹)': f"{component.get('position', 0):.2f}",
                                        'Amplitude': f"{component.get('amplitude', 0):.2f}",
                                        'FWHM (cm⁻¹)': f"{component.get('fwhm', 0):.2f}"
                                    }
                                    
                                    # Add assignment if available
                                    if peak_assignments and i < len(peak_assignments):
                                        row['Assignment'] = peak_assignments[i]
                                else:
                                    # Handle case where there aren't enough components
                                    row = {
                                        'Peak': i+1,
                                        'Position (cm⁻¹)': "N/A",
                                        'Amplitude': "N/A",
                                        'FWHM (cm⁻¹)': "N/A"
                                    }
                                    if peak_assignments and i < len(peak_assignments):
                                        row['Assignment'] = peak_assignments[i]
                                
                                results_data.append(row)
                            
                            # Display the results
                            results_df = pd.DataFrame(results_data)
                            st.table(results_df)
                            
                            # Add manual parameter adjustment section
                            with st.expander("Manual Parameter Adjustment", expanded=False):
                                st.write("Fine-tune peak parameters by adjusting the sliders below:")
                                
                                # Initialize adjusted parameters with current fit parameters
                                if 'adjusted_params' not in st.session_state or st.session_state.adjusted_params is None:
                                    st.session_state.adjusted_params = st.session_state.fit_params.copy() if st.session_state.fit_params is not None else None
                                
                                if st.session_state.adjusted_params is None:
                                    st.warning("No valid parameters to adjust. Please complete peak fitting first.")
                                else:
                                    adjusted_params = st.session_state.adjusted_params.copy()
                                    
                                    # Controls for each peak
                                    for i in range(st.session_state.num_peaks):
                                        peak_container = st.container()
                                        with peak_container:
                                            st.write(f"**Peak {i+1}**")
                                            
                                            # Make sure we have enough parameters for this peak
                                            if i*4+3 < len(adjusted_params):
                                                # Extract current parameters for this peak
                                                amp = adjusted_params[i*4]
                                                pos = adjusted_params[i*4+1]
                                                width = adjusted_params[i*4+2]
                                                baseline_i = adjusted_params[i*4+3]
                                                
                                                # Create columns for peak parameters
                                                col1, col2 = st.columns(2)
                                                
                                                with col1:
                                                    # Position - allow adjustments within ±20 cm-1 of current value
                                                    pos_range = 20.0  # cm-1
                                                    new_pos = st.slider(
                                                        f"Position {i+1} (cm⁻¹)", 
                                                        min_value=float(pos - pos_range), 
                                                        max_value=float(pos + pos_range), 
                                                        value=float(pos),
                                                        step=0.1,
                                                        key=f"pos_adjust_{i}"
                                                    )
                                                    
                                                    # Width - allow adjustments within 0.1x to 5x current value
                                                    min_width = max(0.1, width * 0.2)
                                                    max_width = width * 5.0
                                                    new_width = st.slider(
                                                        f"Width {i+1}", 
                                                        min_value=float(min_width), 
                                                        max_value=float(max_width), 
                                                        value=float(width),
                                                        step=0.1,
                                                        key=f"width_adjust_{i}"
                                                    )
                                                
                                                with col2:
                                                    # Amplitude - allow adjustments within 0.1x to 3x current value
                                                    min_amp = max(0.1, amp * 0.1)
                                                    max_amp = amp * 3.0
                                                    new_amp = st.slider(
                                                        f"Amplitude {i+1}", 
                                                        min_value=float(min_amp), 
                                                        max_value=float(max_amp),
                                                        value=float(amp),
                                                        step=max(0.1, amp * 0.01),
                                                        key=f"amp_adjust_{i}"
                                                    )
                                                    
                                                    # Individual baseline - typically small, allow adjustments around current value
                                                    max_baseline = max(baseline_i * 3.0, 
                                                                    np.median(sample_spectrum['Intensity']) * 0.1 if 'sample_spectrum' in locals() else 10.0)
                                                    new_baseline_i = st.slider(
                                                        f"Individual Baseline {i+1}", 
                                                        min_value=0.0, 
                                                        max_value=float(max_baseline),
                                                        value=float(baseline_i),
                                                        step=1.0,
                                                        key=f"baseline_i_adjust_{i}"
                                                    )
                                                
                                                # Update adjusted parameters
                                                adjusted_params[i*4] = new_amp
                                                adjusted_params[i*4+1] = new_pos
                                                adjusted_params[i*4+2] = new_width
                                                adjusted_params[i*4+3] = new_baseline_i
                                            else:
                                                st.error(f"Not enough parameters for Peak {i+1}")
                                    
                                    # Global baseline adjustment
                                    if len(adjusted_params) > 0:
                                        global_baseline = adjusted_params[-1]
                                        new_global_baseline = st.slider(
                                            "Global Baseline",
                                            min_value=float(max(0, global_baseline * 0.5)),
                                            max_value=float(global_baseline * 2.0 + 
                                                        (np.median(sample_spectrum['Intensity']) * 0.1 if 'sample_spectrum' in locals() else 10.0)),
                                            value=float(global_baseline),
                                            step=1.0,
                                            key="global_baseline_adjust"
                                        )
                                        adjusted_params[-1] = new_global_baseline
                                    else:
                                        st.error("No parameters available for adjustment")
                                    
                                    # Update the plot with adjusted parameters
                                    col1, col2 = st.columns(2)
                                    with col1:
                                        update_preview = st.button("Update Preview")
                                    with col2:
                                        save_adjustments = st.button("Save Adjustments")
                                    
                                    if update_preview or save_adjustments:
                                        # Calculate the fit with adjusted parameters
                                        y_fit = multi_lorentzian(sample_spectrum['Raman_shift'].values, *adjusted_params)
                                        
                                        # Generate components with adjusted parameters
                                        adjusted_components = generate_peak_components(
                                            sample_spectrum['Raman_shift'].values, 
                                            adjusted_params, 
                                            st.session_state.num_peaks
                                        )
                                        
                                        # Create a new plot
                                        fig = go.Figure()
                                        
                                        # Add original data
                                        fig.add_trace(go.Scatter(
                                            x=sample_spectrum['Raman_shift'], 
                                            y=sample_spectrum['Intensity'], 
                                            mode='markers', 
                                            name='Data',
                                            marker=dict(size=4, color='black')
                                        ))
                                        
                                        # Add total fit
                                        fig.add_trace(go.Scatter(
                                            x=sample_spectrum['Raman_shift'], 
                                            y=y_fit, 
                                            mode='lines', 
                                            name='Adjusted Fit',
                                            line=dict(color='red', width=2)
                                        ))
                                        
                                        # Add individual peak components
                                        colors = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow']
                                        for i, component in enumerate(adjusted_components[:-1]):
                                            peak_name = f"Peak {i+1}"
                                            if peak_assignments and i < len(peak_assignments):
                                                peak_name = f"Peak {i+1}: {peak_assignments[i]}"
                                                
                                            fig.add_trace(go.Scatter(
                                                x=component['x'], 
                                                y=component['y'], 
                                                mode='lines', 
                                                name=peak_name,
                                                line=dict(color=colors[i % len(colors)], width=1, dash='dash')
                                            ))
                                        
                                        # Add baseline
                                        if len(adjusted_components) > 0:
                                            fig.add_trace(go.Scatter(
                                                x=adjusted_components[-1]['x'], 
                                                y=adjusted_components[-1]['y'], 
                                                mode='lines', 
                                                name='Baseline',
                                                line=dict(color='gray', width=1, dash='dot')
                                            ))
                                        
                                        # Update layout
                                        fig.update_layout(
                                            title="Adjusted Peak Deconvolution",
                                            xaxis_title="Raman Shift (cm⁻¹)",
                                            yaxis_title="Intensity",
                                            height=400
                                        )
                                        
                                        # Show adjusted fit plot
                                        st.plotly_chart(fig, use_container_width=True)
                                        
                                        # Calculate fit metrics
                                        if len(sample_spectrum['Raman_shift']) > 0:
                                            raman_shift = sample_spectrum['Raman_shift'].values
                                            intensity = sample_spectrum['Intensity'].values
                                            y_predicted = multi_lorentzian(raman_shift, *adjusted_params)
                                            
                                            # Calculate R²
                                            ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
                                            ss_residual = np.sum((intensity - y_predicted) ** 2)
                                            r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0
                                            
                                            # Calculate RMSE
                                            rmse = np.sqrt(np.mean((intensity - y_predicted) ** 2))
                                            
                                            # Display fit metrics
                                            st.write(f"**Fit Metrics:** R² = {r_squared:.4f}, RMSE = {rmse:.2f}")
                                        
                                        # Save the adjusted parameters if requested
                                        if save_adjustments:
                                            st.session_state.adjusted_params = adjusted_params
                                            st.session_state.fit_params = adjusted_params
                                            st.success("Parameters saved successfully!")
                            
                            # Add option to apply fit to entire map
                            st.subheader("Map Analysis")
                            if st.button("Apply Fit to Entire Map"):
                                # Use adjusted parameters if available, otherwise use original fit
                                map_params = st.session_state.adjusted_params if 'adjusted_params' in st.session_state else st.session_state.fit_params
                                
                                # Create a progress bar
                                progress_bar = st.progress(0)
                                
                                # Analyze the map
                                st.session_state.map_results = analyze_peak_map(
                                    st.session_state.data,
                                    map_params,
                                    st.session_state.num_peaks,
                                    progress_bar
                                )
                                
                                # Indicate completion
                                st.success("Map analysis complete!")
                
                # Tab 2: Map Analysis
                with tab2:
                    st.subheader("Raman Map Analysis")
                    
                    if st.session_state.map_results is not None:
                        # Create a dropdown to select the parameter to visualize
                        map_params = list(st.session_state.map_results.keys())
                        selected_param = st.selectbox("Select parameter to visualize", map_params)
                        
                        # Get the data for the selected parameter
                        map_data = st.session_state.map_results[selected_param]
                        
                        # Add colorscale controls
                        col1, col2 = st.columns(2)
                        with col1:
                            min_val = st.number_input("Min value", 
                                                   value=float(np.nanmin(map_data.values)),
                                                   key=f"min_{selected_param}")
                        with col2:
                            max_val = st.number_input("Max value", 
                                                   value=float(np.nanmax(map_data.values)),
                                                   key=f"max_{selected_param}")
                        
                        # Create the heatmap
                        fig = px.imshow(
                            map_data,
                            aspect='equal',
                            color_continuous_scale='viridis',
                            range_color=[min_val, max_val]
                        )
                        
                        # Update layout
                        fig.update_layout(
                            title=f"{selected_param} Map",
                            xaxis_title="X Position",
                            yaxis_title="Y Position",
                            coloraxis_colorbar=dict(
                                title=selected_param,
                                len=0.8,
                                yanchor="middle",
                                y=0.5,
                                xanchor="right",
                                x=1.1
                            ),
                            height=600
                        )
                        
                        # Show the map
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("Please fit peaks in the 'Peak Fitting' tab and apply the fit to the map.")
                
                # Tab 3: Advanced Visualization
                with tab3:
                    st.subheader("Advanced Visualization")
                    
                    if st.session_state.map_results is not None:
                        # Create scatter plots, 3D plots, etc.
                        st.write("Select parameters for scatter plot")
                        
                        # Get map parameters
                        map_params = list(st.session_state.map_results.keys())
                        
                        # Parameters selection
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            x_param = st.selectbox("X Parameter", map_params, index=0, key="scatter_x")
                        with col2:
                            y_param = st.selectbox("Y Parameter", map_params, index=min(1, len(map_params)-1), key="scatter_y")
                        with col3:
                            color_param = st.selectbox("Color Parameter", ["None"] + map_params, index=min(2, len(map_params)), key="scatter_color")
                        
                        # Prepare data for scatter plot
                        scatter_data = []
                        for i in range(map_data.shape[0]):
                            for j in range(map_data.shape[1]):
                                x_val = st.session_state.map_results[x_param].iloc[i, j]
                                y_val = st.session_state.map_results[y_param].iloc[i, j]
                                
                                if not pd.isna(x_val) and not pd.isna(y_val):
                                    point = {
                                        'x': x_val,
                                        'y': y_val,
                                        'point_x': j,  # x coordinate in the map
                                        'point_y': i   # y coordinate in the map
                                    }
                                    
                                    # Add color if selected
                                    if color_param != "None":
                                        point['color'] = st.session_state.map_results[color_param].iloc[i, j]
                                    
                                    scatter_data.append(point)
                        
                        # Create DataFrame
                        scatter_df = pd.DataFrame(scatter_data)
                        
                        # Add colorbar controls for the scatter plot
                        if color_param != "None":
                            st.write("Colorbar Range for Scatter Plot:")
                            color_min = np.nanmin(scatter_df['color']) if not scatter_df.empty else 0
                            color_max = np.nanmax(scatter_df['color']) if not scatter_df.empty else 1
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                scatter_cmin = st.number_input(
                                    "Min value", 
                                    value=float(color_min),
                                    key=f"scatter_cmin_{color_param}"
                                )
                            with col2:
                                scatter_cmax = st.number_input(
                                    "Max value", 
                                    value=float(color_max),
                                    key=f"scatter_cmax_{color_param}"
                                )
                                
                            # Select colorscale
                            colorscale = st.selectbox(
                                "Color scale", 
                                ["viridis", "plasma", "inferno", "magma", "cividis", 
                                 "turbo", "RdBu", "RdYlBu", "spectral", "jet"],
                                index=0,
                                key="scatter_colorscale"
                            )
                        
                        # Create scatter plot
                        if color_param == "None":
                            fig = px.scatter(
                                scatter_df, 
                                x='x', 
                                y='y',
                                labels={
                                    'x': x_param,
                                    'y': y_param
                                },
                                title=f"{y_param} vs {x_param}"
                            )
                        else:
                            fig = px.scatter(
                                scatter_df, 
                                x='x', 
                                y='y',
                                color='color',
                                color_continuous_scale=colorscale,
                                range_color=[scatter_cmin, scatter_cmax],
                                labels={
                                    'x': x_param,
                                    'y': y_param,
                                    'color': color_param
                                },
                                title=f"{y_param} vs {x_param} (colored by {color_param})"
                            )
                        
                        # Update layout
                        fig.update_layout(
                            height=600,
                            xaxis=dict(title=x_param),
                            yaxis=dict(title=y_param),
                        )
                        
                        # Add option to show regression line
                        if color_param == "None" and not scatter_df.empty:
                            show_regression = st.checkbox("Show regression line", value=False)
                            if show_regression:
                                # Add regression line
                                x_data = scatter_df['x']
                                y_data = scatter_df['y']
                                
                                # Remove NaN values
                                mask = ~np.isnan(x_data) & ~np.isnan(y_data)
                                x_data = x_data[mask]
                                y_data = y_data[mask]
                                
                                if len(x_data) > 1:  # Need at least 2 points for regression
                                    # Calculate regression line
                                    slope, intercept = np.polyfit(x_data, y_data, 1)
                                    line_x = np.array([min(x_data), max(x_data)])
                                    line_y = slope * line_x + intercept
                                    
                                    # Add to plot
                                    fig.add_trace(go.Scatter(
                                        x=line_x, 
                                        y=line_y, 
                                        mode='lines', 
                                        name=f'y = {slope:.3f}x + {intercept:.3f}',
                                        line=dict(color='red', width=2, dash='dash')
                                    ))
                                    
                                    # Add R² value
                                    correlation = np.corrcoef(x_data, y_data)[0, 1]
                                    r_squared = correlation**2
                                    st.info(f"Regression: y = {slope:.4f}x + {intercept:.4f}, R² = {r_squared:.4f}")
                        
                        # Show scatter plot
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Add 3D visualization
                        st.subheader("3D Surface Plot")

                        # Select parameter for 3D visualization
                        surface_param = st.selectbox("Parameter for 3D visualization", map_params, key="surface_param")

                        # Create 3D surface plot
                        surface_data = st.session_state.map_results[surface_param]

                        # Check if the data is too large for smooth 3D rendering
                        max_points_3d = 10000  # Arbitrary limit for smooth 3D rendering
                        total_points = surface_data.size

                        if total_points > max_points_3d:
                            st.warning(f"Large dataset detected ({total_points} points). Downsampling for 3D visualization.")
                            # Calculate downsample factor
                            downsample_factor = int(np.ceil(np.sqrt(total_points / max_points_3d)))
                            # Downsample the data
                            surface_data = surface_data.iloc[::downsample_factor, ::downsample_factor]
                            st.info(f"Downsampled by factor {downsample_factor} to {surface_data.size} points")

                        # Create x and y coordinates
                        x = np.array(surface_data.columns)
                        y = np.array(surface_data.index)
                        z = surface_data.values

                        # Add colorbar controls for the 3D surface plot
                        st.write("Colorbar Range for 3D Surface Plot:")
                        surface_min = np.nanmin(surface_data.values)
                        surface_max = np.nanmax(surface_data.values)

                        col1, col2 = st.columns(2)
                        with col1:
                            surface_cmin = st.number_input(
                                "Min value", 
                                value=float(surface_min),
                                key=f"surface_cmin_{surface_param}"
                            )
                        with col2:
                            surface_cmax = st.number_input(
                                "Max value", 
                                value=float(surface_max),
                                key=f"surface_cmax_{surface_param}"
                            )
                            
                        # Select colorscale for the 3D plot
                        surface_colorscale = st.selectbox(
                            "Color scale for 3D plot", 
                            ["viridis", "plasma", "inferno", "magma", "cividis", 
                            "turbo", "RdBu", "RdYlBu", "spectral", "jet"],
                            index=0,
                            key="surface_colorscale"
                        )

                        # Add axis range controls for the 3D surface plot
                        # X-axis range controls
                        st.write("X-Axis Range for 3D Surface Plot:")
                        x_min = np.min(x)
                        x_max = np.max(x)

                        col1, col2 = st.columns(2)
                        with col1:
                            x_axis_min = st.number_input(
                                "X-Axis Min", 
                                value=float(x_min),
                                key=f"x_axis_min_{surface_param}"
                            )
                        with col2:
                            x_axis_max = st.number_input(
                                "X-Axis Max", 
                                value=float(x_max),
                                key=f"x_axis_max_{surface_param}"
                            )

                        # Y-axis range controls
                        st.write("Y-Axis Range for 3D Surface Plot:")
                        y_min = np.min(y)
                        y_max = np.max(y)

                        col1, col2 = st.columns(2)
                        with col1:
                            y_axis_min = st.number_input(
                                "Y-Axis Min", 
                                value=float(y_min),
                                key=f"y_axis_min_{surface_param}"
                            )
                        with col2:
                            y_axis_max = st.number_input(
                                "Y-Axis Max", 
                                value=float(y_max),
                                key=f"y_axis_max_{surface_param}"
                            )

                        # Z-axis range controls
                        st.write("Z-Axis Range for 3D Surface Plot:")
                        z_min = np.nanmin(surface_data.values)
                        z_max = np.nanmax(surface_data.values)

                        col1, col2 = st.columns(2)
                        with col1:
                            z_axis_min = st.number_input(
                                "Z-Axis Min", 
                                value=float(z_min),
                                key=f"z_axis_min_{surface_param}"
                            )
                        with col2:
                            z_axis_max = st.number_input(
                                "Z-Axis Max", 
                                value=float(z_max),
                                key=f"z_axis_max_{surface_param}"
                            )

                        # Create the figure with colorscale settings
                        fig = go.Figure(data=[go.Surface(
                            z=z, 
                            x=x, 
                            y=y,
                            colorscale=surface_colorscale,
                            cmin=surface_cmin,
                            cmax=surface_cmax
                        )])

                        # Update layout with all axis ranges
                        fig.update_layout(
                            title=f"3D Surface Plot of {surface_param}",
                            scene=dict(
                                xaxis=dict(range=[x_axis_min, x_axis_max], title="X Position"),
                                yaxis=dict(range=[y_axis_min, y_axis_max], title="Y Position"),
                                zaxis=dict(range=[z_axis_min, z_axis_max], title=surface_param)
                            ),
                            height=700
                        )

                        # Add camera controls for better viewing angles
                        st.write("3D View Controls:")
                        eye_x = st.slider("Camera X", -2.5, 2.5, 1.25, 0.05, key=f"eye_x_{surface_param}")
                        eye_y = st.slider("Camera Y", -2.5, 2.5, 1.25, 0.05, key=f"eye_y_{surface_param}")
                        eye_z = st.slider("Camera Z", -2.5, 2.5, 0.5, 0.05, key=f"eye_z_{surface_param}")

                        # Update camera position
                        fig.update_layout(
                            scene_camera=dict(
                                eye=dict(x=eye_x, y=eye_y, z=eye_z)
                            )
                        )

                        # Show 3D plot
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Add option to save the current results
                        st.subheader("Export Results")
                        export_format = st.selectbox("Export format", ["CSV", "Excel", "JSON"])
                        
                        if st.button("Export Analysis Results"):
                            # Create a temporary directory to store exports
                            with tempfile.TemporaryDirectory() as temp_dir:
                                export_path = os.path.join(temp_dir, f"raman_analysis_{surface_param}")
                                
                                if export_format == "CSV":
                                    # Export all parameters to CSV
                                    for param, data in st.session_state.map_results.items():
                                        param_path = f"{export_path}_{param}.csv"
                                        data.to_csv(param_path)
                                    
                                    # Create a zip file with all CSVs
                                    zip_path = f"{export_path}.zip"
                                    import zipfile
                                    with zipfile.ZipFile(zip_path, 'w') as zipf:
                                        for param in st.session_state.map_results.keys():
                                            param_path = f"{export_path}_{param}.csv"
                                            zipf.write(param_path, os.path.basename(param_path))
                                    
                                    # Read the zip file
                                    with open(zip_path, 'rb') as f:
                                        zip_data = f.read()
                                    
                                    # Offer download
                                    b64 = base64.b64encode(zip_data).decode()
                                    href = f'<a href="data:application/zip;base64,{b64}" download="raman_analysis.zip">Download ZIP file</a>'
                                    st.markdown(href, unsafe_allow_html=True)
                                
                                elif export_format == "Excel":
                                    # Export all parameters to Excel sheets
                                    excel_path = f"{export_path}.xlsx"
                                    with pd.ExcelWriter(excel_path) as writer:
                                        for param, data in st.session_state.map_results.items():
                                            data.to_excel(writer, sheet_name=param[:31])  # Excel sheet names limited to 31 chars
                                    
                                    # Read the Excel file
                                    with open(excel_path, 'rb') as f:
                                        excel_data = f.read()
                                    
                                    # Offer download
                                    b64 = base64.b64encode(excel_data).decode()
                                    href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="raman_analysis.xlsx">Download Excel file</a>'
                                    st.markdown(href, unsafe_allow_html=True)
                                
                                elif export_format == "JSON":
                                    # Export to JSON (convert to nested dict first)
                                    json_data = {}
                                    for param, data in st.session_state.map_results.items():
                                        json_data[param] = data.to_dict()
                                    
                                    # Add metadata
                                    json_data['metadata'] = {
                                        'material': material_name if 'material_name' in locals() else "Unknown",
                                        'timestamp': pd.Timestamp.now().isoformat(),
                                        'num_peaks': st.session_state.num_peaks,
                                        'spectrum_range': [
                                            float(st.session_state.data['Raman_shift'].min()),
                                            float(st.session_state.data['Raman_shift'].max())
                                        ]
                                    }
                                    
                                    # Convert to JSON string
                                    json_str = json.dumps(json_data)
                                    
                                    # Offer download
                                    b64 = base64.b64encode(json_str.encode()).decode()
                                    href = f'<a href="data:application/json;base64,{b64}" download="raman_analysis.json">Download JSON file</a>'
                                    st.markdown(href, unsafe_allow_html=True)
                    else:
                        st.info("Please fit peaks in the 'Peak Fitting' tab and apply the fit to the map.")
                
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
                st.exception(e)
    else:
        st.info("Please upload a Raman spectra file to start analysis.")

if __name__ == "__main__":
    main()