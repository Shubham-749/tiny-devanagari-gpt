"""Manual-collection scraper for Hindi: Prabhat Khabar (prabhatkhabar.com) news articles.

prabhatkhabar.com's robots.txt (checked 2026-08-16) allows general crawling
(`Allow: /`) with a handful of specific disallows (wp-admin, login, some
tracking query params) that don't affect ordinary article or category pages.

Article URLs vary in depth (e.g. /national/<slug>, /state/<region>/<city>/<slug>)
with no direct ID-only route, so discovery works the same way as the Nepali
Setopati scraper: paginate each category's listing (/<category>/page/N) and
collect article links from there, then fetch each article page for its body
text (div.story-content).

Usage:
    python scrape_prabhatkhabar.py --pages-per-category 20 --out data/raw/prabhatkhabar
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

BASE_URL = "https://www.prabhatkhabar.com"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (research-scraper for LMA course project; "
        "contact: shubhampaliwal3202@gmail.com)"
    )
}
REQUEST_DELAY_SECONDS = 0.8

# Empirically derived from the homepage's top-level nav categories.
DEFAULT_CATEGORIES = [
    "national", "world", "state", "business", "sports", "entertainment",
    "education", "religion", "automobile", "prabhat-khabar-special",
]


def is_article_path(path: str) -> bool:
    """Heuristic: article slugs are long, hyphen-heavy, and have no query string."""
    last_segment = path.rstrip("/").split("/")[-1]
    return last_segment.count("-") >= 3 and len(last_segment) > 20 and "?" not in path


def article_links_for_category(session: requests.Session, category: str, page: int) -> list[str]:
    """Return article URLs listed on one page of a category's listing."""
    url = f"{BASE_URL}/{category}" if page == 1 else f"{BASE_URL}/{category}/page/{page}"
    resp = get_with_retry(session, url, headers=HEADERS, timeout=20)
    if resp.status_code != 200:
        return []
    soup = BeautifulSoup(resp.text, "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith(BASE_URL + "/"):
            path = href[len(BASE_URL) + 1:].rstrip("/")
            if is_article_path(path):
                links.add(f"{BASE_URL}/{path}")
    return sorted(links)


def fetch_article(session: requests.Session, url: str) -> str | None:
    """Fetch an article page and extract its clean body text."""
    resp = get_with_retry(session, url, headers=HEADERS, timeout=20)
    if resp.status_code != 200:
        return None
    soup = BeautifulSoup(resp.text, "html.parser")
    body_el = soup.select_one("div.story-content")
    if body_el is None:
        return None
    return normalize_unicode(body_el.get_text(separator=" ", strip=True))


def crawl(pages_per_category: int, out_dir: Path, categories: list[str]) -> None:
    """Crawl each category's listing pages, fetching and saving new articles."""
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
                    (out_dir / f"prabhatkhabar_{article_id}.txt").write_text(text, encoding="utf-8")

                    stats = word_char_stats(text)
                    manifest.write(json.dumps({
                        "source_url": url, "category": category, "hash": h, **stats,
                    }, ensure_ascii=False) + "\n")
                    manifest.flush()

                    accepted += 1
                    if accepted % 25 == 0:
                        print(f"[progress] accepted={accepted} (category={category}, page={page})")

                # A "stale" page is one that yielded zero newly-accepted
                # documents -- whether because every link was already seen,
                # or because the "new" links all failed the quality filter
                # (short teasers, live-blogs, non-Hindi). Either way, once a
                # category goes 5 pages without adding anything, its listing
                # can still return non-empty pages of near-misses all the way
                # to the page limit, costing hours for zero new documents.
                if accepted == accepted_before_page:
                    consecutive_stale_pages += 1
                    if consecutive_stale_pages >= 5:
                        break
                else:
                    consecutive_stale_pages = 0

    print(f"Done. accepted={accepted} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages-per-category", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "prabhatkhabar")
    args = parser.parse_args()
    crawl(args.pages_per_category, args.out, DEFAULT_CATEGORIES)
