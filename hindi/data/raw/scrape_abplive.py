"""Manual-collection scraper for Hindi: ABP Live (abplive.com) news articles.

abplive.com's robots.txt (checked 2026-08-17) sets `Allow: /` for all user
agents (plus a few irrelevant disallows) and has no Claude/Anthropic-specific
block (unlike Amar Ujala, Jansatta, News18 Hindi, and Bhaskar, all checked
and rejected for this project on that basis).

Article URLs end in a numeric ID with no simpler ID-only route, so discovery
paginates each category's listing (/<category>/page-N) and collects links
from there -- same pattern as the other news scrapers in this project.
Article body is div#article-hstick-inner.

Usage:
    python scrape_abplive.py --pages-per-category 100 --out data/raw/abplive
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from text_utils import content_hash, is_mostly_devanagari, normalize_unicode, word_char_stats
from http_utils import get_with_retry

BASE_URL = "https://www.abplive.com"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (research-scraper for LMA course project; "
        "contact: shubhampaliwal3202@gmail.com)"
    )
}
REQUEST_DELAY_SECONDS = 0.8
ARTICLE_URL_RE = re.compile(r"-\d{6,}$")

DEFAULT_CATEGORIES = [
    "news/india", "news/world", "news/technology", "news/crime", "news/auto",
    "business", "business/stock-market", "business/cryptocurrency",
    "entertainment/bollywood", "entertainment/regional-cinema",
    "entertainment/television", "entertainment/ott",
    "sports/cricket", "sports/ipl", "sports/hockey", "sports/kabaddi",
    "technology", "technology/gadgets", "technology/mobile",
    "lifestyle/health", "lifestyle/food", "lifestyle/travel", "lifestyle/relationship",
    "agriculture", "education", "religion",
    "states/bihar", "states/up-uk", "states/rajasthan", "states/maharashtra",
    "states/madhya-pradesh", "states/punjab", "states/jharkhand",
]


def article_links_for_category(session: requests.Session, category: str, page: int) -> list[str]:
    """Return article URLs listed on one page of a category's listing."""
    url = f"{BASE_URL}/{category}" if page == 1 else f"{BASE_URL}/{category}/page-{page}"
    resp = get_with_retry(session, url, headers=HEADERS, timeout=20)
    if resp.status_code != 200:
        return []
    soup = BeautifulSoup(resp.text, "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith(BASE_URL + "/") and ARTICLE_URL_RE.search(href):
            links.add(href)
    return sorted(links)


def fetch_article(session: requests.Session, url: str) -> str | None:
    """Fetch an article page and extract its clean body text."""
    resp = get_with_retry(session, url, headers=HEADERS, timeout=20)
    if resp.status_code != 200:
        return None
    soup = BeautifulSoup(resp.text, "html.parser")
    body_el = soup.select_one("div#article-hstick-inner")
    if body_el is None:
        return None
    return normalize_unicode(body_el.get_text(separator=" ", strip=True))


def crawl(pages_per_category: int, out_dir: Path, categories: list[str]) -> None:
    """Crawl each category's listing pages, fetching and saving new articles.

    Stops a category early after 5 consecutive pages that add zero newly
    accepted documents (whether from duplicate links or content that fails
    the quality filter) -- see scrape_prabhatkhabar.py for why.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    seen_urls, seen_hashes = set(), set()
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                seen_urls.add(rec["source_url"])
                seen_hashes.add(rec["hash"])

    session = requests.Session()
    accepted = 0

    with open(manifest_path, "a", encoding="utf-8") as manifest:
        for category in categories:
            consecutive_stale_pages = 0
            for page in range(1, pages_per_category + 1):
                try:
                    links = article_links_for_category(session, category, page)
                except requests.RequestException as e:
                    print(f"[warn] {category} page {page}: {e}")
                    continue
                time.sleep(REQUEST_DELAY_SECONDS)

                if not links:
                    break  # ran out of pages for this category

                new_links = [u for u in links if u not in seen_urls]
                accepted_before_page = accepted

                for url in new_links:
                    seen_urls.add(url)

                    try:
                        text = fetch_article(session, url)
                    except requests.RequestException as e:
                        print(f"[warn] {url}: {e}")
                        continue
                    time.sleep(REQUEST_DELAY_SECONDS)

                    if not text or len(text) < 200 or not is_mostly_devanagari(text):
                        continue
                    h = content_hash(text)
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)

                    article_id = re.sub(r"[^a-zA-Z0-9]+", "_", url.rsplit("/", 1)[-1])[:80]
                    (out_dir / f"abplive_{article_id}.txt").write_text(text, encoding="utf-8")

                    stats = word_char_stats(text)
                    manifest.write(json.dumps({
                        "source_url": url, "category": category, "hash": h, **stats,
                    }, ensure_ascii=False) + "\n")
                    manifest.flush()

                    accepted += 1
                    if accepted % 25 == 0:
                        print(f"[progress] accepted={accepted} (category={category}, page={page})")

                if accepted == accepted_before_page:
                    consecutive_stale_pages += 1
                    if consecutive_stale_pages >= 5:
                        break
                else:
                    consecutive_stale_pages = 0

    print(f"Done. accepted={accepted} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages-per-category", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "abplive")
    args = parser.parse_args()
    crawl(args.pages_per_category, args.out, DEFAULT_CATEGORIES)
