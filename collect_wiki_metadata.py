"""Mu-SHROOM Wikipedia Popularity & Page Metadata Pipeline.

Extracts 30-day pageviews, revision dynamics, and page metadata for all
languages in Helsinki-NLP/mu-shroom.
"""

from datetime import datetime, timedelta, timezone
import json
import os
import re
import time
from urllib.parse import quote, unquote, urlparse
from datasets import load_dataset
import pandas as pd
import requests
from tqdm import tqdm

CACHE_FILE = "wiki_cache_multilingual.json"
HEADERS = {
    "User-Agent": "MuShroomPopularityResearch/1.0 (linyao.du@helsinki.fi; supervisor: timothee.mickus@helsinki.fi)"
}


def get_time_window():
    """Calculate UTC time window (last 30 days)."""
    now_utc = datetime.now(timezone.utc)
    end_dt = now_utc - timedelta(days=1)
    start_dt = end_dt - timedelta(days=29)

    return {
        "start_str": start_dt.strftime("%Y%m%d"),
        "end_str": end_dt.strftime("%Y%m%d"),
        "mw_start": start_dt.strftime("%Y-%m-%dT00:00:00Z"),
        "mw_end": end_dt.strftime("%Y-%m-%dT23:59:59Z"),
    }


def parse_wiki_url(wiki_url):
    """Parse Wikipedia URL for any language, supporting /wiki/ and /zh-cn/, /zh-tw/ variants."""
    if not isinstance(wiki_url, str) or "wikipedia.org" not in wiki_url:
        return None, None

    parsed = urlparse(wiki_url)
    project = parsed.netloc

    # Strip path prefix
    title_raw = re.sub(
        r"^/(wiki|zh|zh-cn|zh-hans|zh-hant|zh-tw|zh-hk|zh-mo|zh-sg|zh-my)/",
        "",
        parsed.path,
    )
    title = unquote(title_raw).strip("/")
    return project, title


def fetch_metrics(wiki_url, cache, time_window):
    """Fetch metrics for a single Wikipedia page (cache first)."""
    if not wiki_url or wiki_url in cache:
        return

    project, title = parse_wiki_url(wiki_url)
    if not title:
        cache[wiki_url] = {
            "views_30d": 0,
            "daily_avg": 0,
            "edits_30d": 0,
            "editors_30d": 0,
            "page_size": 0,
            "watchers": "Fewer than 30",
            "protection": "None",
            "analysis_url": None,
        }
        return

    title_encoded = quote(title, safe="")
    analysis_url = f"https://pageviews.wmcloud.org/?project={project}&pages={title_encoded}&range=latest-30"

    res = {
        "views_30d": 0,
        "daily_avg": 0,
        "edits_30d": 0,
        "editors_30d": 0,
        "page_size": 0,
        "watchers": "Fewer than 30",
        "protection": "None",
        "analysis_url": analysis_url,
    }

    # 1. Pageviews REST API
    pv_url = f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{project}/all-access/user/{title_encoded}/daily/{time_window['start_str']}/{time_window['end_str']}"
    try:
        resp = requests.get(pv_url, headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            items = resp.json().get("items", [])
            total_views = sum(item["views"] for item in items)
            res["views_30d"] = total_views
            res["daily_avg"] = (
                int(round(total_views / len(items))) if items else 0
            )
    except Exception:
        pass

    # 2. MediaWiki Action API
    mw_url = f"https://{project}/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "info|revisions",
        "inprop": "protection|watchers",
        "rvprop": "user|timestamp",
        "rvstart": time_window["mw_end"],
        "rvend": time_window["mw_start"],
        "rvlimit": 500,
    }
    try:
        mresp = requests.get(
            mw_url, params=params, headers=HEADERS, timeout=10
        )
        if mresp.status_code == 200:
            pages = mresp.json().get("query", {}).get("pages", {})
            pdata = next(iter(pages.values()), {})

            res["page_size"] = pdata.get("length", 0)
            res["watchers"] = pdata.get("watchers", "Fewer than 30")
            prot = pdata.get("protection", [])
            res["protection"] = prot[0].get("level") if prot else "None"

            revs = pdata.get("revisions", [])
            res["edits_30d"] = len(revs)
            res["editors_30d"] = len(
                set(r.get("user") for r in revs if "user" in r)
            )
    except Exception:
        pass

    cache[wiki_url] = res


def attach_and_clean_metrics(df, cache):
    """Attach metadata and standardize types for safe Parquet export."""
    metrics_cols = [
        "views_30d",
        "daily_avg",
        "edits_30d",
        "editors_30d",
        "page_size",
        "watchers",
        "protection",
        "analysis_url",
    ]

    for col in metrics_cols:
        df[col] = df["wikipedia_url"].apply(
            lambda u: cache.get(u, {}).get(col, None)
        )

    # Convert integer types
    int_cols = ["views_30d", "daily_avg", "edits_30d", "editors_30d", "page_size"]
    for c in int_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    # Convert string types
    df["watchers"] = df["watchers"].astype(str)
    df["protection"] = df["protection"].astype(str)
    df["analysis_url"] = df["analysis_url"].astype(str)

    # Numeric watcher count (under 30 set to 0 for modeling)
    df["watchers_count"] = pd.to_numeric(
        df["watchers"].replace("Fewer than 30", 0), errors="coerce"
    ).fillna(0).astype(int)

    return df


def main():
    time_window = get_time_window()
    print(f"Time window (UTC): {time_window['start_str']} - {time_window['end_str']}")

    # Load local persistent cache
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)
        print(f"Loaded existing local cache: {len(cache)} pages")

    # 1. Load raw Mu-SHROOM dataset (all splits)
    print("Loading Mu-SHROOM dataset...")
    val_df = load_dataset(
        "Helsinki-NLP/mu-shroom", "all", split="validation"
    ).to_pandas()
    test_df = load_dataset(
        "Helsinki-NLP/mu-shroom", "all", split="test"
    ).to_pandas()

    all_urls = list(
        set(val_df["wikipedia_url"].dropna()).union(
            set(test_df["wikipedia_url"].dropna())
        )
    )
    urls_to_fetch = [u for u in all_urls if u not in cache]
    print(
        f"Total pages: {len(all_urls)}, Cache hits: {len(all_urls) - len(urls_to_fetch)}, To fetch: {len(urls_to_fetch)}"
    )

    # 2. Fetch incrementally (if needed)
    if urls_to_fetch:
        for i, url in enumerate(tqdm(urls_to_fetch, desc="Fetching Metadata")):
            fetch_metrics(url, cache, time_window)
            time.sleep(0.08)

            if (i + 1) % 50 == 0:
                with open(CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False, indent=2)

        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)

    # 3. Attach feature columns
    print("Aligning and cleaning data...")
    val_augmented = attach_and_clean_metrics(val_df, cache)
    test_augmented = attach_and_clean_metrics(test_df, cache)

    # 4. Export
    os.makedirs("data", exist_ok=True)
    val_augmented.to_parquet("data/val_all_with_pop.parquet", index=False)
    val_augmented.to_csv("data/val_all_with_pop.csv", index=False)

    test_augmented.to_parquet("data/test_all_with_pop.parquet", index=False)
    test_augmented.to_csv("data/test_all_with_pop.csv", index=False)

    print("Successfully exported to data/ folder!")


if __name__ == "__main__":
    main()