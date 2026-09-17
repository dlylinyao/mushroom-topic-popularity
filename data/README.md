# Mu-SHROOM Wikipedia Popularity Pipeline

Extracts Wikipedia traffic, edit dynamics, and article metadata for all languages in the **Mu-SHROOM** dataset (`validation`: 499 rows, `test`: 1,902 rows).

---

## 📌 Data Snapshot & Reproducibility

* **Observation Window (UTC)**: `2026-08-16` to `2026-09-14` (30 days)
* **Entities Cached**: 2,385 unique Wikipedia pages saved in `wiki_cache_multilingual.json`.
* **Execution**: Running with the cache takes **~1 second**; without cache, it re-fetches from Wikimedia APIs with rate limiting.

---

## 🚀 Quickstart

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run pipeline (exports to data/):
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

| Column | Type | Description |
| :--- | :--- | :--- |
| `views_30d` | `int` | Total pageviews over the 30-day window (human traffic). |
| `daily_avg` | `int` | Average daily pageviews over the 30-day window. |
| `edits_30d` | `int` | Revisions made within the 30-day window. |
| `editors_30d` | `int` | Unique active editors within the 30-day window. |
| `page_size` | `int` | Article size in bytes. |
| `protection` | `str` | Edit protection level (e.g., `None`, `autoconfirmed`). |
| `watchers` | `str` | Raw watcher count from API (`"Fewer than 30"` if < 30). |
| `watchers_count` | `int` | Cleaned numeric watcher count (`"Fewer than 30"` mapped to `0`). |
| `analysis_url` | `str` | Direct link to the Wikimedia Pageviews Analysis tool. |