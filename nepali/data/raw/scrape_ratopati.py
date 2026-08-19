"""Manual-collection scraper for Nepali: Ratopati (ratopati.com) news articles.

ratopati.com's robots.txt (checked 2026-08-15) allows all paths but specifies
`Crawl-delay: 20`, which this script honors as a hard minimum between
requests -- a full crawl of N articles takes at least 20*N seconds, so run
this in the background over a long stretch rather than expecting it to
finish quickly.

Article story IDs redirect from the bare `/story/<id>` URL to the full
canonical `/story/<id>/<slug>` URL, so -- like the PIB scraper -- we can
discover content by walking a contiguous ID range instead of needing to
paginate category listings.

Usage:
    python scrape_ratopati.py --start 584909 --count 200 --out data/raw/ratopati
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
from http_utils import get_with_retry

BASE_URL = "https://www.ratopati.com/story"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (research-scraper for LMA course project; "
        "contact: shubhampaliwal3202@gmail.com)"
    )
}
CRAWL_DELAY_SECONDS = 20  # robots.txt: Crawl-delay: 20


def fetch_article(session: requests.Session, story_id: int) -> dict | None:
    """Fetch a Ratopati story by ID (follows the redirect to the slugged URL)."""
    resp = get_with_retry(session, f"{BASE_URL}/{story_id}", headers=HEADERS, timeout=20)
    if resp.status_code != 200:
        return None

    soup = BeautifulSoup(resp.text, "html.parser")
    body_el = soup.select_one("div.news-container")
    if body_el is None:
        return None

    text = normalize_unicode(body_el.get_text(separator=" ", strip=True))
    title_el = soup.select_one("h1")
    return {
        "story_id": story_id,
        "title": normalize_unicode(title_el.get_text(strip=True)) if title_el else "",
        "body": text,
        "source_url": resp.url,
    }


def crawl(start: int, count: int, out_dir: Path) -> None:
    """Walk `count` story IDs counting down from `start`, saving accepted articles."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    seen_ids, seen_hashes = set(), set()
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                seen_ids.add(rec["story_id"])
                seen_hashes.add(rec["hash"])

    session = requests.Session()
    accepted, checked = 0, 0

    with open(manifest_path, "a", encoding="utf-8") as manifest:
        story_id = start
        while checked < count:
            checked += 1
            story_id -= 1
            if story_id in seen_ids:
                continue

            try:
                article = fetch_article(session, story_id)
            except requests.RequestException as e:
                print(f"[warn] story {story_id}: {e}")
                time.sleep(CRAWL_DELAY_SECONDS)
                continue

            time.sleep(CRAWL_DELAY_SECONDS)

            if article is None:
                continue
            body = article["body"]
            if len(body) < 200 or not is_mostly_devanagari(body):
                continue

            h = content_hash(body)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            (out_dir / f"ratopati_{story_id}.txt").write_text(body, encoding="utf-8")

            stats = word_char_stats(body)
            manifest.write(json.dumps({
                "story_id": story_id, "title": article["title"],
                "source_url": article["source_url"], "hash": h, **stats,
            }, ensure_ascii=False) + "\n")
            manifest.flush()

            accepted += 1
            print(f"[progress] checked={checked}/{count} accepted={accepted} last_id={story_id}")

    print(f"Done. checked={checked} accepted={accepted} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True,
                         help="Story ID to start counting down from (use a recent known-valid ID)")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "ratopati")
    args = parser.parse_args()
    crawl(args.start, args.count, args.out)
