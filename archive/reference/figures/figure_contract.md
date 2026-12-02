# ANCOVA figure contract

Backend: Python (author-selected); quantitative grid with one contrast panel.

Claim: In the analyzed student sample, the baseline-adjusted post-test contrast favors CineMAS, with uncertainty explicitly shown.

Evidence: Existing aggregate ANCOVA coefficient and HC3/t interval, not simulated observations. No individual records or inferred scatter points are plotted or distributed.

Layout: One 88.9 × 45 mm single-column horizontal coefficient plot, neutral zero line, one blue point and 95% interval, direct three-decimal annotation. A single panel carries the whole comparison; no redundant panels.

Statistics: 30 independent students, 15 per group; post-test ~ intercept + group + centered pre-test; common slope; HC3 robust standard errors; t reference, 27 residual degrees of freedom. Pointwise 95% CI; exploratory sensitivity analysis outside the seven-outcome Holm family.

Exports: SVG with editable text, embedded-font PDF, 600 dpi PNG and TIFF, aggregate-only CSV, Python script and QA notes. Python renders all figure previews and exports.

Integrity: No image manipulation, participant points, synthetic data, significance stars, causal labels, or fabricated repeated runs. Source values retain full precision; displayed values have three decimal places.

Final-size check: IEEE's current author guidance specifies 88.9 mm for one column and accepts vector PDF. Verified: [resolution and size](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/). Editable SVG is retained for author use; the manuscript embeds the font-embedded PDF.
