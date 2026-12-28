> This page is about the old Streamlit app in this folder. For Nitida see [`README.md`](../README.md).

# 🚀 Quick Start Guide

Get up and running with Raman Spectra Analysis in 5 minutes!

## 1️⃣ Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/raman-analysis.git
cd raman-analysis

# Install dependencies
pip install -r requirements.txt
```

## 2️⃣ First Run

```bash
streamlit run app.py
```

Your browser will open automatically to `http://localhost:8501`

## 3️⃣ Load Data

### Option A: Upload File
1. Click "Browse files" under **Data Input**
2. Select your Raman data CSV file
3. Choose data format (Standard or Leuven)

### Option B: File Path (for large files)
1. Toggle "Use file path instead of upload"
2. Enter the full path to your data file
3. Click "Load Data"

## 4️⃣ Basic Analysis

### Background Subtraction
1. Expand **Background Subtraction**
2. Select method (Polynomial recommended for beginners)
3. Adjust degree (2-5 typical)
4. Click "Apply Background Subtraction"

### Peak Fitting
1. Select a point to analyze (X, Y coordinates)
2. Choose peak detection method:
   - **Automatic**: Let the app find peaks
   - **Manual**: Specify number and positions
   - **Material Preset**: Use built-in configs
3. Click "Fit Peaks"

## 5️⃣ Visualize Results

### Heatmaps
1. Go to **Map Analysis** tab
2. Select parameter (e.g., "Peak 1 Position")
3. Adjust color scale and range
4. Download as PNG or CSV

### 3D Surface
1. Go to **Advanced Visualization** tab
2. Choose parameter for Z-axis
3. Customize viewing angle and colors
4. Export for publication

## 🎯 Quick Tips

### For First-Time Users
- Start with **automatic peak detection**
- Use **polynomial background** (degree 3)
- Enable **lmfit** for better fitting (if installed)

### For Publication Figures
- Use **📝 Customize Labels** expanders
- Try **Viridis** or **Plasma** colormaps
- Export as **SVG** for vector graphics
- Adjust font sizes for readability

### For Large Datasets
- Use **file path** instead of upload
- Enable **downsampling** in Advanced Options
- Process maps in sections if needed

## 🤖 Using AI Literature Search

### Setup (Optional)
1. Get API keys:
   - Claude: https://console.anthropic.com/
   - Brave Search: https://brave.com/search/api/ (optional)
2. Copy `chiavi.txt.example` to `chiavi.txt`
3. Add your keys to `chiavi.txt`
4. Enter keys in sidebar under "AI Literature Search"

### Usage
1. Enter material name (e.g., "Graphene")
2. Click "Run Literature Analysis"
3. Wait for AI to search and analyze papers
4. Review detected peaks
5. Select peaks to fit

## 📊 Example Workflow: Graphene

```
1. Load graphene Raman data
2. Apply polynomial background (degree 3)
3. Exclude regions: 1300-1400, 1550-1620 cm⁻¹
4. Use "Graphene (D+G bands)" preset
5. Fit peaks → Get D/G ratio
6. Generate 2D map of I_D/I_G ratio
7. Export publication figure
```

## ❓ Troubleshooting

**Peaks not found?**
- Reduce minimum height threshold
- Check if background was subtracted
- Try manual mode with approximate positions

**Fitting fails?**
- Install lmfit: `pip install lmfit`
- Reduce number of peaks
- Adjust initial parameter guesses

**Slow performance?**
- Enable downsampling for large files
- Use file path instead of upload
- Close other applications

## 📚 Next Steps

- Read the full [README](../README.md)
- Check [CONTRIBUTING](../CONTRIBUTING.md) to add features
- Join discussions on GitHub Issues

## 💾 Save Your Settings

1. Configure your preferred settings
2. Go to sidebar → "💾 Save/Load Settings"
3. Enter preset name
4. Click "Export" → Download JSON
5. Share with colleagues or reuse later!

---

**Need Help?** Open an issue on GitHub with:
- Description of the problem
- Steps to reproduce
- Screenshots if applicable
