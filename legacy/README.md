# Legacy scripts and figures

Earlier versions of the analysis, kept for reference. They are superseded by the scripts in `analysis/`
and are **not** maintained: they expect `full_analysis_dataset.csv` in the working directory and write
their figures there, and some use older column names.

| Script | Superseded by |
| :--- | :--- |
| `01_prepare_features.py` | `analysis/01_prepare_dataset.py` |
| `02_statistical_analysis.py`, `02_statistical_analysis_soft.py` | `analysis/02_correlations_and_plots.py` (popularity tertiles, ANOVA) |
| `02_analyze_features_and_languages.py`, `03_analyze_hard_ratio_enriched.py`, `04_dual_definition_analysis.py`, `05_plot_dual_definition_comparison.py` | `analysis/02_correlations_and_plots.py` |
| `06_revised_heatmaps_and_distribution.py` | `analysis/02_correlations_and_plots.py` |

`figures/` holds the outputs of these scripts as they were last generated.
