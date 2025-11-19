# 🔬 Advanced Raman Spectra Analysis

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A powerful, AI-enhanced web application for analyzing Raman spectroscopy data with intelligent peak fitting, mapping capabilities, and literature integration.

![Raman Analysis Demo](Loading_page_loop.gif)

## ✨ Features

### 📊 Core Analysis
- **Multi-Peak Fitting**: Robust Lorentzian peak deconvolution with multiple optimization strategies
- **Background Subtraction**: Multiple methods including polynomial, arPLS, rolling ball, rubberband, and SNIP
- **Excluded Regions**: Define spectral regions to exclude from background fitting
- **Peak Detection**: Automatic, manual, or AI-assisted peak identification
- **Enhanced Fitting**: Support for both scipy's `curve_fit` and `lmfit` for superior convergence

### 🗺️ Spatial Mapping
- **2D Heatmaps**: Visualize peak parameters across spatial coordinates
- **3D Surface Plots**: Interactive 3D visualization with customizable rendering
- **Parameter Maps**: Analyze position, intensity, FWHM, and custom ratios (e.g., I<sub>D</sub>/I<sub>G</sub>)
- **High-Resolution Export**: Publication-quality figures with customizable styling

### 🤖 AI Integration
- **Literature Search**: Automated scientific literature retrieval via Google Scholar and Brave Search
- **Peak Identification**: Claude AI analyzes papers to extract known Raman peaks for your material
- **Smart Suggestions**: AI-powered peak assignment based on published data

### 🎨 Publication-Ready Visualization
- **Customizable Labels**: Full LaTeX/HTML support for mathematical notation (e.g., I<sub>D</sub>/I<sub>G</sub>, cm<sup>-1</sup>)
- **Font Control**: Adjust title, axis, tick, and legend font sizes
- **Multiple Export Formats**: PNG, SVG, HTML for figures and CSV for data
- **Color Schemes**: 8+ scientific color scales optimized for different parameter types

### 💾 Settings Management
- **Export/Import Presets**: Save your complete analysis configuration as JSON
- **Built-in Presets**: Quick-start configurations for Graphene, Silicon, and Diamond
- **Configuration Includes**: Background methods, peak selections, fitting parameters, and excluded regions

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Quick Start

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/raman-analysis.git
cd raman-analysis
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the application**
```bash
streamlit run app.py
```

The app will open automatically in your default web browser at `http://localhost:8501`

## 📦 Dependencies

### Core Libraries
- `streamlit` - Web interface framework
- `pandas` & `numpy` - Data manipulation
- `scipy` - Scientific computing and optimization
- `plotly` - Interactive visualizations

### Optional (for enhanced features)
- `lmfit` - Advanced peak fitting (recommended)
- `anthropic` - Claude AI integration for literature search
- `scholarly` - Google Scholar API
- `PyPDF2` - PDF text extraction
- `beautifulsoup4` - Web scraping
- `requests` - HTTP requests

See [requirements.txt](requirements.txt) for complete list.

## 📖 Usage

### Basic Workflow

1. **Load Data**
   - Upload your Raman data file or provide a file path
   - Supported formats: Standard CSV, Leuven format
   - Handles large files with downsampling options

2. **Background Subtraction**
   - Choose method: Polynomial, arPLS, Rolling Ball, Rubberband, or SNIP
   - Define excluded regions to protect peak areas
   - Preview before/after comparison

3. **Peak Fitting**
   - **Automatic**: Let the algorithm detect peaks
   - **Manual**: Specify number of peaks and initial parameters
   - **Literature-based**: Use AI to find published peak positions
   - **Material Presets**: Quick start for common materials

4. **Spatial Mapping**
   - Analyze entire 2D/3D maps automatically
   - Select parameters to visualize (position, intensity, FWHM, ratios)
   - Export heatmaps and 3D surfaces

5. **Export Results**
   - Download fitted parameters as CSV
   - Save publication-quality figures (PNG/SVG)
   - Export analysis settings for reproducibility

### AI Literature Search

To use AI-powered peak identification:

1. Get API keys:
   - **Claude API**: [console.anthropic.com](https://console.anthropic.com/)
   - **Brave Search** (optional): [brave.com/search/api]([[https://brave.com/search/api/](https://api-dashboard.search.brave.com/app/plans?tab=ai)](https://api-dashboard.search.brave.com/app/plans?tab=ai))

2. Enter API keys in the sidebar under "🤖 AI Literature Search"

3. Input your material name and click "Run Literature Analysis"

The AI will:
- Search Google Scholar and/or Brave Search for relevant papers
- Download and extract text from PDFs
- Analyze content to identify known Raman peaks
- Provide peak positions, assignments, and literature citations

## 🎯 Advanced Features

### Custom Settings Export

Save your complete analysis configuration:
```json
{
  "background_subtraction": {
    "enabled": true,
    "params": {"method": "polynomial", "degree": 3},
    "excluded_regions": [[1200, 1300], [2500, 2600]]
  },
  "peaks": {
    "filtered_peaks": [
      {"position": 1350, "assignment": "D band", "height": 1000, "width": 50}
    ]
  }
}
```

Share presets with colleagues or maintain consistent analysis across projects!

### LaTeX Support

All labels support mathematical notation:
- Subscripts: `I_{D}/I_{G}` → I<sub>D</sub>/I<sub>G</sub>
- Superscripts: `cm^{-1}` → cm<sup>-1</sup>
- Greek letters: `\omega`, `\lambda`, `\alpha`

### Peak Region Exclusion

Protect strong peaks from affecting background subtraction:
1. Enable "Exclude Peak Regions"
2. Define regions (e.g., 1300-1400 cm⁻¹ for D band)
3. Background fit ignores these regions

## 📊 File Format Requirements

### Standard Format
```csv
x_coord,y_coord,Raman_shift,Intensity
0,0,100,1500
0,0,101,1520
0,1,100,1480
...
```

### Leuven Format
Specialized format with header and transposed data structure.

## 🛠️ Troubleshooting

### Common Issues

**"lmfit not available"**
- Install: `pip install lmfit`
- Provides more robust fitting with better convergence

**"AI Integration: Libraries not installed"**
- Install optional dependencies: `pip install anthropic scholarly PyPDF2 beautifulsoup4`

**Large files loading slowly**
- Enable downsampling in "Advanced Options"
- Use file path instead of upload for files >200MB

**Peak fitting fails to converge**
- Try different fitting method (lmfit recommended)
- Adjust initial parameters manually
- Subtract background first
- Reduce number of peaks

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io)
- Peak fitting powered by [scipy](https://scipy.org) and [lmfit](https://lmfit.github.io/lmfit-py/)
- AI analysis using [Claude](https://anthropic.com) by Anthropic
- Scientific literature via [Google Scholar](https://scholar.google.com) and [Brave Search](https://brave.com/search/api/)

## 📧 Contact

For questions, issues, or suggestions, please open an issue on GitHub.

## 🔖 Citation

If you use this tool in your research, please cite:

```bibtex
@software{raman_analysis,
  title = {Advanced Raman Spectra Analysis},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/yourusername/raman-analysis}
}
```

---

**Made with ❤️ for the spectroscopy community**
