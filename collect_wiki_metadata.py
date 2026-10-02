"""Mu-SHROOM Wikipedia Popularity & Page Metadata Pipeline.

End-to-end pipeline extracting:
- 30-day pageviews and edit dynamics
- Page length in bytes (redirect-resolved)
- Inlinks (All, Direct, Indirect via Toolforge Link Count API)
- Outlinks (internal article links matching XTools)
- External references (citations & extlinks count)
- Diagnostic verification URLs (Pageviews, Toolforge, XTools)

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
    title_raw = re.sub(
        r"^/(wiki|zh|zh-cn|zh-hans|zh-hant|zh-tw|zh-hk|zh-mo|zh-sg|zh-my)/",
        "",
        parsed.path,
    )
    title = unquote(title_raw).strip("/")
    return project, title


def get_inlinks_toolforge(project, title):
    """Fetch inlinks from linkcount.toolforge.org API, fallback to official backlinks."""
    url = f"https://linkcount.toolforge.org/api?project={project}&page={quote(title)}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            wikilinks = data.get("wikilinks", {})
            return {
                "inlinks_all": wikilinks.get("all", 0),
                "inlinks_direct": wikilinks.get("direct", 0),
                "inlinks_indirect": wikilinks.get("indirect", 0),
            }
    except Exception:
        pass

    # MediaWiki Backlinks fallback
    mw_url = f"https://{project}/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "list": "backlinks",
        "bltitle": title,
        "bllimit": 500,
    }
    try:
        mresp = requests.get(
            mw_url, params=params, headers=HEADERS, timeout=8
        )
        if mresp.status_code == 200:
            bls = mresp.json().get("query", {}).get("backlinks", [])
            return {
                "inlinks_all": len(bls),
                "inlinks_direct": len(bls),
                "inlinks_indirect": 0,
            }
    except Exception:
        pass

    return {"inlinks_all": 0, "inlinks_direct": 0, "inlinks_indirect": 0}


def get_outlinks_and_extlinks(project, title):
    """Fetch all internal links (matching XTools) and external reference links."""
    mw_url = f"https://{project}/w/api.php"
    params = {
        "action": "parse",
        "format": "json",
        "page": title,
        "prop": "links|externallinks",
        "redirects": 1,
    }
    outlinks_internal = 0
    extlinks_count = 0
    try:
        resp = requests.get(mw_url, params=params, headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            parse_data = resp.json().get("parse", {})
            links = parse_data.get("links", [])
            outlinks_internal = len(links)
            extlinks_count = len(parse_data.get("externallinks", []))
    except Exception:
        pass
    return outlinks_internal, extlinks_count


def get_real_page_length(project, title):
    """Fetch real page length in bytes (following redirects)."""
    mw_url = f"https://{project}/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "redirects": 1,
        "prop": "info",
    }
    try:
        resp = requests.get(mw_url, params=params, headers=HEADERS, timeout=8)
        if resp.status_code == 200:
            pages = resp.json().get("query", {}).get("pages", {})
            pdata = next(iter(pages.values()), {})
            return pdata.get("length", 0)
    except Exception:
        pass
    return 0


def fetch_metrics(wiki_url, cache, time_window):
    """Fetch metrics incrementally for a single Wikipedia page."""
    required_keys = {
        "page_length_bytes",
        "inlinks_all",
        "inlinks_direct",
        "inlinks_indirect",
        "outlinks_count",
        "extlinks_count",
    }

    if wiki_url in cache and required_keys.issubset(cache[wiki_url].keys()):
        return

    project, title = parse_wiki_url(wiki_url)
    if not title:
        cache[wiki_url] = {
            "views_30d": 0,
            "daily_avg": 0,
            "edits_30d": 0,
            "editors_30d": 0,
            "watchers": "Fewer than 30",
            "protection": "None",
            "analysis_url": None,
            "page_length_bytes": 0,
            "inlinks_all": 0,
            "inlinks_direct": 0,
            "inlinks_indirect": 0,
            "outlinks_count": 0,
            "extlinks_count": 0,
        }
        return

    res = cache.get(
        wiki_url,
        {
            "views_30d": 0,
            "daily_avg": 0,
            "edits_30d": 0,
            "editors_30d": 0,
            "watchers": "Fewer than 30",
            "protection": "None",
        },
    )

    title_encoded = quote(title, safe="")
    res["analysis_url"] = (
        f"https://pageviews.wmcloud.org/?project={project}&pages={title_encoded}&range=latest-30"
    )

    # Fetch pageviews only on cold start
    if "views_30d" not in cache.get(wiki_url, {}):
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

    if "watchers" not in cache.get(wiki_url, {}):
        mw_url = f"https://{project}/w/api.php"
        params = {
            "action": "query",
            "format": "json",
            "titles": title,
            "redirects": 1,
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

    # Incrementally fetch 6 graph topology metrics
    inlinks_data = get_inlinks_toolforge(project, title)
    res["inlinks_all"] = inlinks_data["inlinks_all"]
    res["inlinks_direct"] = inlinks_data["inlinks_direct"]
    res["inlinks_indirect"] = inlinks_data["inlinks_indirect"]

    res["outlinks_count"], res["extlinks_count"] = get_outlinks_and_extlinks(
        project, title
    )
    res["page_length_bytes"] = get_real_page_length(project, title)

    cache[wiki_url] = res


def sync_cache_urls_and_clean(cache):
    modified = False
    for url, item in cache.items():
        if not isinstance(item, dict):
            continue

        # Remove deprecated fields
        if "page_size" in item:
            item.pop("page_size", None)
            modified = True
        if "inlinks_count" in item:
            item.pop("inlinks_count", None)
            modified = True

        # Check for missing URLs
        if "inlinks_url" not in item or "xtools_url" not in item:
            project, title = parse_wiki_url(url)
            if project and title:
                title_encoded = quote(title, safe="")
                title_xtools = quote(title.replace(" ", "_"), safe="")
                item["inlinks_url"] = (
                    f"https://linkcount.toolforge.org/?project={project}&page={title_encoded}"
                )
                item["xtools_url"] = (
                    f"https://xtools.wmcloud.org/articleinfo/{project}/{title_xtools}"
                )
                modified = True

    return modified


def attach_and_clean_metrics(df, cache):
    """Attach metadata and strictly order columns."""
    for col in ["page_size", "inlinks_count"]:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    # Strictly ordered metadata columns (16 total)
    metadata_ordered_cols = [
        "views_30d",
        "daily_avg",
        "edits_30d",
        "editors_30d",
        "watchers",
        "watchers_count",
        "protection",
        "analysis_url",
        "page_length_bytes",
        "inlinks_all",
        "inlinks_direct",
        "inlinks_indirect",
        "inlinks_url",
        "outlinks_count",
        "extlinks_count",
        "xtools_url",
    ]

    for col in metadata_ordered_cols:
        if col == "watchers_count":
            continue
        df[col] = df["wikipedia_url"].apply(
            lambda u: cache.get(u, {}).get(col, None)
        )

    int_cols = [
        "views_30d",
        "daily_avg",
        "edits_30d",
        "editors_30d",
        "page_length_bytes",
        "inlinks_all",
        "inlinks_direct",
        "inlinks_indirect",
        "outlinks_count",
        "extlinks_count",
    ]
    for c in int_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    df["watchers"] = df["watchers"].astype(str)
    df["protection"] = df["protection"].astype(str)
    df["analysis_url"] = df["analysis_url"].astype(str)
    df["inlinks_url"] = df["inlinks_url"].astype(str)
    df["xtools_url"] = df["xtools_url"].astype(str)
    df["watchers_count"] = (
        pd.to_numeric(
            df["watchers"].replace("Fewer than 30", 0), errors="coerce"
        )
        .fillna(0)
        .astype(int)
    )

    base_cols = [c for c in df.columns if c not in metadata_ordered_cols]
    return df[base_cols + metadata_ordered_cols]


def main():
    time_window = get_time_window()
    print(
        f"Time window (UTC): {time_window['start_str']} - {time_window['end_str']}"
    )

    # 1. Load local cache
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)
        print(f"Loaded existing local cache: {len(cache)} pages")

    # 2. Load dataset
    val_local = "data/val_all_with_pop.csv"
    test_local = "data/test_all_with_pop.csv"

    if os.path.exists(val_local) and os.path.exists(test_local):
        print(f"Loading from local CSV files: {val_local}, {test_local}")
        val_df = pd.read_csv(val_local)
        test_df = pd.read_csv(test_local)
    else:
        print("Loading Mu-SHROOM dataset from HuggingFace...")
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

    # 3. Check which pages require the 6 API metrics
    required_keys = {
        "page_length_bytes",
        "inlinks_all",
        "inlinks_direct",
        "inlinks_indirect",
        "outlinks_count",
        "extlinks_count",
    }
    urls_to_fetch = [
        u
        for u in all_urls
        if u not in cache or not required_keys.issubset(cache[u].keys())
    ]
    print(
        f"Total unique pages: {len(all_urls)}, Up-to-date in cache: {len(all_urls) - len(urls_to_fetch)}, To fetch: {len(urls_to_fetch)}"
    )

    # 4. Run API fetching (skipped if already up-to-date)
    if urls_to_fetch:
        for i, url in enumerate(
            tqdm(urls_to_fetch, desc="Fetching Metadata API")
        ):
            fetch_metrics(url, cache, time_window)
            time.sleep(0.08)

            if (i + 1) % 50 == 0:
                with open(CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False, indent=2)

    # 5. Sync URLs to cache and save to disk
    print(
        "Syncing inlinks_url & xtools_url into cache and cleaning deprecated keys..."
    )
    sync_cache_urls_and_clean(cache)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    print(f"✅ Cache file successfully written to disk: {CACHE_FILE}")

    # 6. Align, clean, and reorder
    print("Aligning and cleaning data...")
    val_augmented = attach_and_clean_metrics(val_df, cache)
    test_augmented = attach_and_clean_metrics(test_df, cache)

    # 7. Export unified data files
    os.makedirs("data", exist_ok=True)
    val_augmented.to_parquet("data/val_all_with_pop.parquet", index=False)
    val_augmented.to_csv("data/val_all_with_pop.csv", index=False)

    test_augmented.to_parquet("data/test_all_with_pop.parquet", index=False)
    test_augmented.to_csv("data/test_all_with_pop.csv", index=False)

    print("🎉 All datasets and JSON cache successfully aligned and saved!")


if __name__ == "__main__":
    main()