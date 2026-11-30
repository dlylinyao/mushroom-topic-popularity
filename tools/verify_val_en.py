"""Verification script: Test link metrics extraction on English validation subset.

Does NOT modify your main code or main cache file.
"""

from urllib.parse import quote, unquote, urlparse
import pandas as pd
import requests
from tqdm import tqdm

HEADERS = {
    "User-Agent": "MuShroomPopularityResearch/1.0 (linyao.du@helsinki.fi; supervisor: timothee.mickus@helsinki.fi)"
}


def parse_wiki_url(wiki_url):
    """Extract project and decoded title from URL."""
    if not isinstance(wiki_url, str) or "wikipedia.org" not in wiki_url:
        return None, None
    parsed = urlparse(wiki_url)
    project = parsed.netloc
    title_raw = parsed.path.replace("/wiki/", "").strip("/")
    title = unquote(title_raw)
    return project, title


def get_inlinks_toolforge(project, title):
    """Fetch inlinks from linkcount.toolforge.org API (matches the website exactly)."""
    # Try the Toolforge API first (matches the web tool exactly)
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

    # Fall back to the MediaWiki API if Toolforge times out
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

            # Count all internal links (no ns=0 filter) to match XTools
            outlinks_internal = len(links)

            # External links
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
        "redirects": 1,  # follow redirects to get the real page size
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


def main():
    # 1. Load the validation CSV
    print("Reading val_all_with_pop.csv...")
    df = pd.read_csv("data/val_all_with_pop.csv")

    # 2. Select English items (50)
    en_df = df[df["lang"] == "EN"].copy()
    print(f"Total English validation samples: {len(en_df)}")

    # Use the first 10 items for a quick test, or all 50
    sample_df = en_df.head(10).copy()  # use en_df.copy() for all 50
    print(f"Testing on {len(sample_df)} samples...\n")

    results = []
    for _, row in tqdm(
        sample_df.iterrows(),
        total=len(sample_df),
        desc="Verifying EN Metadata",
    ):
        url = row["wikipedia_url"]
        old_size = row.get("page_size", 0)
        views = row.get("views_30d", 0)

        project, title = parse_wiki_url(url)
        if not title:
            continue

        # Fetch the metrics
        inlinks = get_inlinks_toolforge(project, title)
        outlinks, extlinks = get_outlinks_and_extlinks(project, title)
        real_length = get_real_page_length(project, title)

        results.append(
            {
                "id": row["id"],
                "title": title,
                "url": url,
                "views_30d": views,
                "old_page_size": old_size,
                "page_length_bytes": real_length,
                "inlinks_all": inlinks["inlinks_all"],
                "inlinks_direct": inlinks["inlinks_direct"],
                "inlinks_indirect": inlinks["inlinks_indirect"],
                "outlinks_count": outlinks,
                "extlinks_count": extlinks,
            }
        )

    # 3. Build a DataFrame and show it
    res_df = pd.DataFrame(results)

    print("\n" + "=" * 90)
    print("VERIFICATION RESULTS (PREVIEW)")
    print("=" * 90)
    display_cols = [
        "title",
        "old_page_size",
        "page_length_bytes",
        "inlinks_all",
        "outlinks_count",
        "extlinks_count",
    ]
    print(res_df[display_cols].to_string(index=False))

    # 4. Export a separate file for checking
    res_df.to_csv("val_en_verified.csv", index=False)
    print("\n[SUCCESS] Verified data exported to 'val_en_verified.csv'!")


if __name__ == "__main__":
    main()