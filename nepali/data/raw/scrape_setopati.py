"""Manual-collection scraper for Nepali: Setopati (setopati.com) news articles.

setopati.com's robots.txt (checked 2026-08-15) disallows only /login, /cms,
/preview, /mail -- ordinary article and category-listing pages are permitted.

Article URLs look like https://www.setopati.com/<category>/<id> and have no
direct ID-only route, so discovery works by paginating each category's
listing page (?page=N) and collecting article links from there, then
fetching each article page for its body text (div.editor-box).

Usage:
    python scrape_setopati.py --pages-per-category 20 --out data/raw/setopati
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

BASE_URL = "https://www.setopati.com"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (research-scraper for LMA course project; "
        "contact: shubhampaliwal3202@gmail.com)"
    )
}
REQUEST_DELAY_SECONDS = 0.8
ARTICLE_LINK_RE = re.compile(r"https://www\.setopati\.com/([a-z-]+(?:/[a-z-]+)?)/(\d+)$")

# Nepali/Devanagari script is used by Setopati, but "Devanagari" here covers
# both Nepali and Hindi text -- the scripts are shared. Since this source is
# exclusively Nepali content, we don't need a separate language check beyond
# the script filter already applied in text_utils.

# Discovered empirically from the homepage's article links (see project notes);
# re-derive with discover_categories() if the site's section structure changes.
DEFAULT_CATEGORIES = [
    "politics", "social", "opinion", "readers-opinion", "blog", "literature",
    "nepali-brand", "keta-keti-kura", "global/asia", "global/america",
    "global/europe", "global/middleeast", "global/other-global",
    "kinmel/economy", "kinmel/business", "kinmel/banking", "kinmel/tourism",
    "kinmel/information-technology", "kinmel/medical", "kinmel/jewellery",
    "kinmel/others", "sports/cricket", "sports/football", "sports/npl",
    "sports/volleyball", "sports/sports-activity", "art/art-activity",
    "art/bollywood", "art/music", "art/interview", "ghumphir/ghumphir-experience",
    "cover-story/the-wheels",
]


def discover_categories(session: requests.Session) -> list[str]:
    """Extract category slugs from article links on the homepage."""
    resp = get_with_retry(session, BASE_URL + "/", headers=HEADERS, timeout=20)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    cats = set()
    for a in soup.find_all("a", href=True):
        m = ARTICLE_LINK_RE.match(a["href"])
        if m:
            cats.add(m.group(1))
    return sorted(cats)


def article_links_for_category(session: requests.Session, category: str, page: int) -> list[str]:
    """Return article URLs listed on one page of a category's listing."""
    url = f"{BASE_URL}/{category}"
    resp = get_with_retry(session, url, params={"page": page} if page > 1 else {}, headers=HEADERS, timeout=20)
    if resp.status_code != 200:
        return []
    soup = BeautifulSoup(resp.text, "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        if ARTICLE_LINK_RE.match(a["href"]):
            links.add(a["href"])
    return sorted(links)


def fetch_article(session: requests.Session, url: str) -> str | None:
    """Fetch an article page and extract its clean body text."""
    resp = get_with_retry(session, url, headers=HEADERS, timeout=20)
    if resp.status_code != 200:
        return None
    soup = BeautifulSoup(resp.text, "html.parser")
    body_el = soup.select_one("div.editor-box")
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

                    article_id = url.rstrip("/").rsplit("/", 1)[-1]
                    (out_dir / f"setopati_{article_id}.txt").write_text(text, encoding="utf-8")

                    stats = word_char_stats(text)
                    manifest.write(json.dumps({
                        "source_url": url, "category": category, "hash": h, **stats,
                    }, ensure_ascii=False) + "\n")
                    manifest.flush()

                    accepted += 1
                    if accepted % 25 == 0:
                        print(f"[progress] accepted={accepted} (category={category}, page={page})")

                # A "stale" page yields zero newly-accepted documents (either
                # every link was already seen, or the "new" ones all failed
                # the quality filter). See scrape_prabhatkhabar.py for why
                # this early-stop exists.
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
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "setopati")
    parser.add_argument("--rediscover-categories", action="store_true",
                         help="Re-derive categories from the homepage instead of using the built-in list")
    args = parser.parse_args()

    cats = DEFAULT_CATEGORIES
    if args.rediscover_categories:
        cats = discover_categories(requests.Session())
        print(f"Discovered {len(cats)} categories: {cats}")

    crawl(args.pages_per_category, args.out, cats)
