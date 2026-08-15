"""Manual-collection scraper for Hindi: public-domain texts from Hindi Wikisource.

Uses the official MediaWiki API (hi.wikisource.org/w/api.php) rather than
scraping rendered HTML pages directly -- this is the intended, bot-friendly
way to pull content from Wikimedia projects, and its robots.txt is permissive
for well-behaved clients. We still identify our client and rate-limit.

Wikisource content complements PIB's formal press-release register with
older literary/expository Hindi prose (novels, essays, historical texts),
all public domain.

Usage:
    python scrape_hi_wikisource.py --count 3000 --out data/raw/wikisource
"""
import argparse
import json
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from text_utils import content_hash, is_mostly_devanagari, normalize_unicode, word_char_stats

API_URL = "https://hi.wikisource.org/w/api.php"
HEADERS = {
    "User-Agent": (
        "LMA-course-project-scraper/1.0 "
        "(educational NLP corpus collection; contact: shubhampaliwal3202@gmail.com)"
    )
}
REQUEST_DELAY_SECONDS = 0.5
RANDOM_BATCH_SIZE = 50
# Rendered-page boilerplate that isn't part of the actual text.
STRIP_SELECTORS = [".mw-editsection", ".reference", "table", ".noprint", "sup.reference",
                    ".mw-headline-anchor", ".thumbcaption", ".thumb"]


def sample_titles(session: requests.Session, n: int) -> list[str]:
    """Fetch `n` random main-namespace page titles via the MediaWiki API."""
    titles = []
    while len(titles) < n:
        resp = session.get(API_URL, params={
            "action": "query", "list": "random", "rnnamespace": 0,
            "rnlimit": min(RANDOM_BATCH_SIZE, n - len(titles)), "format": "json",
        }, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        batch = resp.json()["query"]["random"]
        titles.extend(item["title"] for item in batch)
        time.sleep(REQUEST_DELAY_SECONDS)
    return titles


def fetch_page_text(session: requests.Session, title: str) -> str | None:
    """Fetch a Wikisource page's rendered HTML and extract clean body text."""
    resp = session.get(API_URL, params={
        "action": "parse", "prop": "text", "page": title,
        "format": "json", "formatversion": 2,
    }, headers=HEADERS, timeout=20)
    if resp.status_code != 200:
        return None
    data = resp.json()
    if "error" in data:
        return None

    soup = BeautifulSoup(data["parse"]["text"], "html.parser")
    for selector in STRIP_SELECTORS:
        for tag in soup.select(selector):
            tag.decompose()
    text = normalize_unicode(soup.get_text(separator="\n", strip=True))
    return text


def crawl(count: int, out_dir: Path) -> None:
    """Sample `count` random Wikisource pages, saving accepted ones + a manifest.

    Skips titles already recorded in the manifest, so re-running resumes.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    seen_titles, seen_hashes = set(), set()
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                seen_titles.add(rec["title"])
                seen_hashes.add(rec["hash"])

    session = requests.Session()
    accepted = 0

    with open(manifest_path, "a", encoding="utf-8") as manifest:
        titles = sample_titles(session, count * 2)  # oversample; many will be filtered out
        for title in titles:
            if accepted >= count or title in seen_titles:
                continue
            seen_titles.add(title)

            try:
                text = fetch_page_text(session, title)
            except requests.RequestException as e:
                print(f"[warn] {title!r}: request failed ({e})")
                continue
            time.sleep(REQUEST_DELAY_SECONDS)

            if not text or len(text) < 200 or not is_mostly_devanagari(text):
                continue

            h = content_hash(text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            safe_name = "".join(c if c.isalnum() else "_" for c in title)[:80]
            text_path = out_dir / f"wikisource_{safe_name}_{h[:8]}.txt"
            text_path.write_text(text, encoding="utf-8")

            stats = word_char_stats(text)
            manifest.write(json.dumps({
                "title": title, "source_url": f"https://hi.wikisource.org/wiki/{title}",
                "hash": h, **stats,
            }, ensure_ascii=False) + "\n")
            manifest.flush()

            accepted += 1
            if accepted % 25 == 0:
                print(f"[progress] accepted={accepted}/{count}")

    print(f"Done. accepted={accepted} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "wikisource")
    args = parser.parse_args()
    crawl(args.count, args.out)
