"""Manual-collection scraper for Nepali: Baahrakhari (baahrakhari.com) news articles.

baahrakhari.com's robots.txt (checked 2026-08-17) uses the newer
"Content-Signal" format with no traditional Disallow/Crawl-delay directives
for ordinary crawling -- same permissive category as Wikipedia/Wikisource.

Like Ratopati, the bare `/detail/<id>` URL resolves directly (200, no
redirect needed), so discovery walks a contiguous ID range instead of
needing to paginate category listings. Article body is div.left-side.

Usage:
    python scrape_baahrakhari.py --start 498067 --count 2000 --out data/raw/baahrakhari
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

BASE_URL = "https://baahrakhari.com/detail"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (research-scraper for LMA course project; "
        "contact: shubhampaliwal3202@gmail.com)"
    )
}
REQUEST_DELAY_SECONDS = 0.8


def fetch_article(session: requests.Session, article_id: int) -> str | None:
    """Fetch a Baahrakhari article by ID."""
    resp = get_with_retry(session, f"{BASE_URL}/{article_id}", headers=HEADERS, timeout=20)
    if resp.status_code != 200:
        return None
    soup = BeautifulSoup(resp.text, "html.parser")
    body_el = soup.select_one("div.left-side")
    if body_el is None:
        return None
    return normalize_unicode(body_el.get_text(separator=" ", strip=True))


def crawl(start: int, count: int, out_dir: Path) -> None:
    """Walk `count` article IDs counting down from `start`, saving accepted articles."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    seen_ids, seen_hashes = set(), set()
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                seen_ids.add(rec["article_id"])
                seen_hashes.add(rec["hash"])

    session = requests.Session()
    accepted, checked = 0, 0

    with open(manifest_path, "a", encoding="utf-8") as manifest:
        article_id = start
        while checked < count:
            checked += 1
            article_id -= 1
            if article_id in seen_ids:
                continue

            try:
                text = fetch_article(session, article_id)
            except requests.RequestException as e:
                print(f"[warn] article {article_id}: {e}")
                time.sleep(2)
                continue
            time.sleep(REQUEST_DELAY_SECONDS)

            if not text or len(text) < 200 or not is_mostly_devanagari(text):
                continue
            h = content_hash(text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            (out_dir / f"baahrakhari_{article_id}.txt").write_text(text, encoding="utf-8")

            stats = word_char_stats(text)
            manifest.write(json.dumps({
                "article_id": article_id, "source_url": f"{BASE_URL}/{article_id}",
                "hash": h, **stats,
            }, ensure_ascii=False) + "\n")
            manifest.flush()

            accepted += 1
            if accepted % 25 == 0:
                print(f"[progress] checked={checked}/{count} accepted={accepted} last_id={article_id}")

    print(f"Done. checked={checked} accepted={accepted} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "baahrakhari")
    args = parser.parse_args()
    crawl(args.start, args.count, args.out)
