"""
Skill definitions for the Raman AI agent.

Each skill is a structured workflow that teaches the model exactly how to
use its tools to accomplish a specific type of task. Skills are injected
into the system prompt when relevant, dramatically improving the quality
of tool usage for small models.

A skill contains:
  - name: identifier
  - description: when this skill applies
  - keywords: trigger words to detect relevance
  - workflow: step-by-step instructions with exact tool call sequences
"""

from typing import List, Dict, Any


SKILLS: List[Dict[str, Any]] = [
    # ------------------------------------------------------------------
    # SKILL 1: Literature Research
    # ------------------------------------------------------------------
    {
        "name": "literature_research",
        "description": "Deep literature search for a material's Raman properties",
        "keywords": [
            "literature", "search", "papers", "research", "published",
            "known peaks", "reference", "what are the peaks", "identify",
            "assignment", "characterize", "characterise",
        ],
        "workflow": """## SKILL: Literature Research

When the user asks about literature, known peaks, or peak assignments for a material:

**Step 1 — Search literature (ALWAYS do this first)**
Call `search_literature` with a specific query. Good query patterns:
- "{material} Raman spectroscopy characteristic peaks"
- "{material} Raman spectrum vibrational modes"
The tool auto-downloads papers and returns text excerpts.

**Step 2 — Check if user has a fit (optional)**
Look at the analysis context. If "Fit performed: Yes", call `get_current_peaks` and `get_spectrum_image`. If "Fit performed: No", SKIP these — do NOT call get_spectrum_image (it will fail). Just proceed to Step 3 with literature data only.

**Step 3 — ALWAYS write a complete analysis regardless of fit status**

If the user HAS fitted peaks:
- Present the known literature peaks for the material
- Compare with the user's fitted peaks in a table
- Interpret any shifts or deviations

If the user does NOT have fitted peaks yet:
- Present the known literature peaks for the material as a complete, standalone answer
- Include a final note: "Once you fit your spectrum, I can compare your peaks with these literature values."
- DO NOT stop or ask the user to come back. Deliver the literature research NOW.

### Response structure

#### Known Raman Peaks of {material}
For each peak found in literature:
- **Position** (cm-1) — **Assignment** (vibrational mode) — Source: (author, year)

#### Comparison with Your Data (only if fit exists)
| Literature Peak | Your Peak | Difference | Assignment |
|---|---|---|---|
| 1350 cm-1 | 1347 cm-1 | -3 cm-1 | D band |

#### Interpretation
- Physical meaning of the known peaks
- (If fit exists) shifts, intensities, ratios observed in the user's data

Always cite specific papers with author and year. Deliver a complete, useful answer based on literature even if the user hasn't fitted their spectrum yet.""",
    },

    # ------------------------------------------------------------------
    # SKILL 2: Full Analysis Summary
    # ------------------------------------------------------------------
    {
        "name": "analysis_summary",
        "description": "Complete overview of the user's Raman analysis with visuals",
        "keywords": [
            "summary", "summarize", "summarise", "overview", "report",
            "tell me about my", "my analysis", "my data", "quality",
            "how is my", "results",
        ],
        "workflow": """## SKILL: Analysis Summary

When the user asks for a summary or overview of their analysis:

**Step 1 — Get analysis state**
Call `get_analysis_summary` to get all numerical details.

**Step 2 — Get fitted peaks**
Call `get_current_peaks` for detailed peak parameters.

**Step 3 — Show the spectrum**
Call `get_spectrum_image` to display the fitted spectrum.

**Step 4 — Propose heatmap parameters** (if map analysis was performed)
Call `propose_heatmap_parameters` to show the user the available map parameters.
The user will select which ones they want to see. Wait for their response.
Then call `get_heatmap_image` for each parameter they selected, with sensible z_min/z_max.

**Step 5 — Write the report**
Structure as:

## Data Overview
- Data mode, number of spectra, spectral range

## Fit Quality
- R-squared value, what it means
- Peak shape used, number of peaks

## Fitted Peaks
| Peak | Position (cm-1) | Amplitude | FWHM (cm-1) |
|---|---|---|---|

## Spatial Distribution (if map)
- Describe what each heatmap shows
- Spatial homogeneity or heterogeneity
- Areas of interest

## Recommendations
- Suggest next steps based on the data quality""",
    },

    # ------------------------------------------------------------------
    # SKILL 3: Peak Assignment
    # ------------------------------------------------------------------
    {
        "name": "peak_assignment",
        "description": "Identify and assign the user's fitted Raman peaks",
        "keywords": [
            "assign", "identify", "what peak", "which peak", "band",
            "mode", "vibration", "D band", "G band", "phonon",
        ],
        "workflow": """## SKILL: Peak Assignment

When the user asks about what their peaks are or wants assignments:

**Step 1 — Get peaks**
Call `get_current_peaks` to see all fitted peak positions.

**Step 2 — Show spectrum**
Call `get_spectrum_image` for visual reference.

**Step 3 — Search literature**
Call `search_literature` with "{material} Raman peaks assignment vibrational modes".
The material name is in the analysis context.

**Step 4 — Assign peaks**
For each user peak, find the closest match in literature and explain:

### Peak Assignments

**Peak 1: {position} cm-1**
- **Assignment:** {vibrational mode name} ({symmetry label if known})
- **Literature value:** {lit_position} cm-1 (Shift: {difference} cm-1)
- **Physical meaning:** What this vibration corresponds to structurally
- **Source:** (author, year)

**Peak 2: {position} cm-1**
...

### Peak Ratios
If relevant (e.g. I_D/I_G for carbon materials), calculate and interpret ratios.

### Notes
- Comment on any unusual shifts or unexpected peaks
- Suggest what might cause deviations from literature values""",
    },

    # ------------------------------------------------------------------
    # SKILL 4: Map Interpretation
    # ------------------------------------------------------------------
    {
        "name": "map_interpretation",
        "description": "Interpret spatial Raman maps and heatmaps",
        "keywords": [
            "map", "spatial", "distribution", "heatmap", "heterogene",
            "homogene", "area", "region", "position map", "variation",
            "across the sample",
        ],
        "workflow": """## SKILL: Map Interpretation

When the user asks about their Raman map or spatial distribution:

**Step 1 — Get analysis summary**
Call `get_analysis_summary` to know available parameters and grid size.

**Step 2 — Let the user choose heatmap parameters**
Call `propose_heatmap_parameters` to show the user all available parameters with their statistics.
The user will select the ones they want to visualise. Wait for their selection.
Then call `get_heatmap_image` for EACH selected parameter with sensible z_min/z_max based on the statistics.

**Step 3 — Interpret the maps**
For each map, describe:
- Overall uniformity or variation
- Any spatial patterns (gradients, clusters, domains)
- Correlation between different parameter maps
- Areas of poor fit quality (low R-squared)
- Physical interpretation of spatial variations

### Structure your response as:

## Spatial Analysis

### Peak Position Maps
- Describe position variations and what they mean (strain, composition)

### Intensity Maps
- Describe intensity variations (thickness, crystallinity, defect density)

### Fit Quality
- Areas of good/poor fitting, possible reasons

### Summary
- Overall sample quality assessment
- Regions of interest for further investigation""",
    },

    # ------------------------------------------------------------------
    # SKILL 5: Compare with Literature
    # ------------------------------------------------------------------
    {
        "name": "literature_comparison",
        "description": "Compare experimental data with published literature values",
        "keywords": [
            "compare", "correlate", "match", "difference", "shift",
            "deviation", "expected", "theoretical", "vs literature",
            "literature value",
        ],
        "workflow": """## SKILL: Literature Comparison

When the user wants to compare their data with published values:

**Step 1 — Get user's peaks and analysis**
Call `get_current_peaks` and `get_analysis_summary`.

**Step 2 — Show the spectrum**
Call `get_spectrum_image`.

**Step 3 — Search literature**
Call `search_literature` with a targeted query for the material.

**Step 4 — Detailed comparison**

### Comparison Table
| Parameter | Your Value | Literature Value | Difference | Significance |
|---|---|---|---|---|
| Peak 1 position | ... | ... | ... | ... |
| Peak 1 FWHM | ... | ... | ... | ... |
| Peak 2 position | ... | ... | ... | ... |
| I(Peak1)/I(Peak2) | ... | ... | ... | ... |

### Analysis of Differences
For each significant difference, explain:
- Possible physical causes (strain, doping, defects, temperature)
- Whether the shift is within normal variation
- What it suggests about the sample

### Conclusion
- Overall agreement with literature
- Key findings from the comparison
- Suggestions for further investigation""",
    },

    # ------------------------------------------------------------------
    # SKILL 6: Multivariate Interpretation
    # ------------------------------------------------------------------
    {
        "name": "multivariate_interpretation",
        "description": "Interpret PCA / NMF / UMAP / clustering / PLS-DA results",
        "keywords": [
            "pca", "nmf", "vca", "mcr", "mcr-als", "umap", "t-sne", "tsne",
            "cluster", "clustering", "k-means", "kmeans", "gmm", "hdbscan",
            "plsda", "pls-da", "multivariate", "component", "loadings",
            "scores", "embedding", "silhouette", "variance explained",
            "explained variance", "centroid", "abundance", "endmember",
        ],
        "workflow": """## SKILL: Multivariate Interpretation

When the user asks about PCA, NMF, UMAP, t-SNE, clustering, or PLS-DA:

**Step 1 — List available models**
Call `list_mva_models` to see what the user has run.
If the list is empty, tell the user to run a model from the Multivariate page and stop. Do NOT fabricate results.

**Step 2 — Get numeric summaries**
For each relevant model, call `get_mva_summary` with its model_id. Use these to anchor your interpretation in real numbers (explained variance, silhouette, cluster sizes, VIP scores, etc.).

**Step 3 — Describe the feature matrix for EACH model individually**
The `get_mva_summary` result contains `feature_kind_description` for the
specific model — USE THAT when writing about what was analyzed. Do NOT
call `get_feature_matrix_info` and use its output to describe a specific
model: it lists ALL feature matrices the session has built, including
leftover ones from earlier runs, which leads to wrong statements like
"PCA was run on peak parameters" when it was actually run on full spectra.

**Step 4 — MANDATORY: Let the user choose visualizations**
Call `propose_mva_figures`. This is REQUIRED before any figure rendering.
The agent loop will PAUSE here — you will stop, a picker dialog opens on the
user's side, they select, and a follow-up message arrives listing the chosen
(model_id, view) pairs. Never guess which figures the user wants, never skip
this step, never call `get_mva_figure_image` before this step has happened
and a user-selection message has arrived.

**Step 5 — Render ONLY user-chosen figures**
After the user's selection message arrives, call `get_mva_figure_image` once
per chosen (model_id, view). Do not render anything that wasn't in the user's
selection list.

**Step 6 — Write the interpretation**

### Overview
Which models the user ran, on what feature matrix, with what preprocessing.

### Key results
- PCA: variance explained per PC, cumulative curve, Kaiser/broken-stick rank.
- NMF/VCA/MCR: reconstruction quality, top-intensity wavenumbers per endmember.
- UMAP/t-SNE: cluster separation in the embedding, bounding box size.
- Clustering: cluster sizes, silhouette/Davies-Bouldin, noise fraction.
- PLS-DA / classifiers: CV accuracy, VIP features, overfitting risk.

### Physical interpretation
- Which wavenumbers drive each loading / endmember / VIP feature.
- If the user has fitted peaks and a material name, correlate top loadings with known vibrational modes (use `search_literature` for the material if needed).
- Spatial patterns: if a map was run, point out heterogeneity / domains in abundance or cluster spatial maps.

### Caveats
- Warn if silhouette < 0.25 (weak clustering), if cumulative PCA variance < 70%, or if VIP is concentrated on very few features.
- Suggest next steps (change k, try VCA if NMF gave dirty endmembers, etc.).""",
    },
]


def get_relevant_skills(user_message: str, max_skills: int = 2) -> List[Dict[str, Any]]:
    """Select the most relevant skills based on the user's message.

    Returns up to ``max_skills`` skill dicts whose keywords match the message.
    """
    message_lower = user_message.lower()
    scored: List[tuple] = []

    for skill in SKILLS:
        score = sum(1 for kw in skill["keywords"] if kw in message_lower)
        if score > 0:
            scored.append((score, skill))

    # Sort by score descending, take top N
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s[1] for s in scored[:max_skills]]
