# Mu-SHROOM Wikipedia Popularity & Link Topology Pipeline

Extracts Wikipedia traffic, edit dynamics, page length, and link topology metrics for all languages in the **Mu-SHROOM** dataset (`validation`: 499 rows, `test`: 1,902 rows).

---

## 📌 Data Snapshot & Reproducibility

* **Observation Window (UTC)**: `2026-08-16` to `2026-09-14` (30 days baseline snapshot)
* **Entities Cached**: 2,385 unique multilingual Wikipedia pages saved in `wiki_cache_multilingual.json`.
* **Execution**: Running with the local cache takes **~1 second** (offline & reproducible); without cache, it re-fetches from Wikimedia and Toolforge APIs with rate limiting.

---

## 🚀 Quickstart

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run pipeline (exports to `data/`):
```bash
python collect_wiki_metadata.py
```

---

## 📂 Output Files (`data/`)

* `val_all_with_pop.parquet` / `.csv` (499 rows)
* `test_all_with_pop.parquet` / `.csv` (1,902 rows)

*Row order and indices of the original Mu-SHROOM dataset are strictly preserved.*

---

## 📊 Feature Dictionary

The pipeline appends 16 strictly aligned metadata features after the original Mu-SHROOM columns:

| Column | Type | Category | Description |
| :--- | :---: | :---: | :--- |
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
