# Wikipedia Topic Popularity and LLM Hallucination in Mu-SHROOM

**Research question:** Are LLM outputs about less prominent Wikipedia topics more hallucinated, across the 14 languages of Mu-SHROOM ([SemEval-2025 Task 3](https://aclanthology.org/2025.semeval-1.322))?

This repository contains:

1. a **metadata pipeline** that adds Wikipedia traffic, edit, page length and link topology features to every item of the Mu-SHROOM `validation` (499 items) and `test` (1,902 items) splits, and
2. the **statistical analysis** relating these features to three hallucination measures (hard ratio, soft ratio, annotator proportion).

**Main findings**

* All six features correlate negatively with all three measures (pooled Spearman ρ = −0.09 to −0.22, all p < 10⁻⁴).
* The effect is small: after controlling for language, model and output length, Wikipedia metadata adds only 2–3 points of R².
* Page length and incoming links are the most informative features. A topic one SD more prominent (PC1) has a 5.1 pp lower hard ratio.

---

## 📌 Data Snapshot & Reproducibility

* **Observation Window (UTC)**: `2026-08-16` to `2026-09-14` (30 days) for page views and edits. Page length and link counts describe the current page version at retrieval time (September–October 2026).
* **Entities Cached**: 2,385 unique multilingual Wikipedia pages saved in `wiki_cache_multilingual.json`.
* **Execution**: Running with the local cache takes **~1 second** (offline & reproducible); without cache, it re-fetches from Wikimedia and Toolforge APIs with rate limiting.

---

## 🗂️ Repository Layout

```
collect_wiki_metadata.py      # Step 0: Wikipedia metadata pipeline (uses the cache below)
wiki_cache_multilingual.json  # cached API responses for 2,385 pages
data/                         # Mu-SHROOM + metadata (val/test) and the merged analysis table
analysis/                     # Steps 1–4: current analysis scripts
results/
  descriptive/                # correlations, heatmaps, trend plots, feature joint distributions
  models/                     # nested models, feature effects, mixed-model check
  models_cv_previous/         # earlier 5-fold CV model (kept for comparison)
tools/verify_val_en.py        # spot check of link metrics on the English validation set
legacy/                       # superseded scripts and figures (see legacy/README.md)
```

---

## 🚀 Quickstart

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Collect Wikipedia metadata (exports to `data/`; run from the repository root):
```bash
python collect_wiki_metadata.py
```

3. Run the analysis (each script can be run from any directory):
```bash
python analysis/01_prepare_dataset.py        # -> data/full_analysis_dataset.csv
python analysis/02_correlations_and_plots.py # -> results/descriptive/
python analysis/03_models.py                 # -> results/models/
python analysis/04_previous_cv_model.py      # -> results/models_cv_previous/
```

| Script | What it does |
| :--- | :--- |
| `01_prepare_dataset.py` | Merges val + test, computes the three hallucination measures (hard ratio, soft ratio, annotator proportion) and log-transformed features. |
| `02_correlations_and_plots.py` | Pooled and per-language Spearman correlations (Bonferroni over 84 tests), heatmaps, binned trend plots, feature joint distributions. |
| `03_models.py` | Nested OLS / binomial GLM models (language → model → language × model → output length → metadata), per-feature effects, prominence score (PC1), mixed-model robustness check. |
| `04_previous_cv_model.py` | Earlier model with 5-fold cross-validation by page, kept to compare with the revised design. |

---

## 📂 Output Files (`data/`)

* `val_all_with_pop.parquet` / `.csv` (499 rows)
* `test_all_with_pop.parquet` / `.csv` (1,902 rows)
* `full_analysis_dataset.csv` (2,401 rows; created by `analysis/01_prepare_dataset.py`)

*Row order and indices of the original Mu-SHROOM dataset are strictly preserved.*

---

## 📊 Feature Dictionary

The pipeline appends 16 strictly aligned metadata features after the original Mu-SHROOM columns:

| Column | Type | Description |
| :--- | :---: | :--- |
| `views_30d` | `int` | Total human pageviews over the 30-day window. |
| `daily_avg` | `int` | Average daily pageviews over the 30-day window. |
| `edits_30d` | `int` | Total revisions made within the 30-day window. |
| `editors_30d` | `int` | Unique active editors within the 30-day window. |
| `watchers` | `str` | Raw watcher count from API (`"Fewer than 30"` if < 30). |
| `watchers_count` | `int` | Cleaned numeric watcher count (`"Fewer than 30"` mapped to `0`). |
| `protection` | `str` | Edit protection level (e.g., `None`, `autoconfirmed`). |
| `analysis_url` | `str` | Direct link to Wikimedia Pageviews Analysis tool. |
| `page_length_bytes` | `int` | Accurate article length in bytes (redirect-resolved). |
| `inlinks_all` | `int` | Total incoming links (Direct + Indirect via Toolforge Link Count). |
| `inlinks_direct` | `int` | Direct wikilink mentions pointing to this article. |
| `inlinks_indirect` | `int` | Mentions pointing via redirect aliases. |
| `inlinks_url` | `str` | Direct link to Toolforge Link Count verification page. |
| `outlinks_count` | `int` | Internal Wikipedia article links (matching XTools). |
| `extlinks_count` | `int` | External reference URLs and citation volume. |
| `xtools_url` | `str` | Direct link to XTools article info dashboard. |
