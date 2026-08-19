"""Manual-collection scraper for any Wikimedia (or Wikimedia-API-compatible) wiki.

Generic across languages and projects (no Hindi/Nepali-specific logic), so it
lives in scripts/ like text_utils.py/http_utils.py -- invoked once per
project via --domain, writing into whichever language's data/raw/ directory
--out points at:

    python scrape_wikimedia.py --domain hi.wikipedia.org --count 150000 --out ../hindi/data/raw/wikipedia
    python scrape_wikimedia.py --domain hi.wikisource.org --count 6000 --out ../hindi/data/raw/wikisource
    python scrape_wikimedia.py --domain ne.wikipedia.org --count 30000 --out ../nepali/data/raw/wikipedia

Uses the official MediaWiki API (`<domain>/w/api.php`) rather than scraping
rendered HTML pages directly -- this is the intended, bot-friendly way to
pull content from Wikimedia projects, and their robots.txt is permissive for
well-behaved clients. We still identify our client and rate-limit.

Discovery walks the main namespace systematically via `list=allpages`
(alphabetically, with a resumable continuation cursor saved to
`<out>/allpages_cursor.txt`) rather than `list=random`: random sampling
without replacement across separate API calls increasingly collides with
already-collected titles as coverage grows, and in practice plateaued hard
after ~4,500 accepted pages on Hindi Wikisource (a batch of thousands of
fresh random draws yielded single digits of new titles). Systematic
pagination has no such collision problem.
"""
import argparse
import json
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from text_utils import content_hash, is_mostly_devanagari, normalize_unicode, word_char_stats
from http_utils import get_with_retry

HEADERS = {
    "User-Agent": (
        "LMA-course-project-scraper/1.0 "
        "(educational NLP corpus collection; contact: shubhampaliwal3202@gmail.com)"
    )
}
REQUEST_DELAY_SECONDS = 0.3
PAGE_BATCH_SIZE = 50
# Rendered-page boilerplate that isn't part of the actual text.
STRIP_SELECTORS = [".mw-editsection", ".reference", "table", ".noprint", "sup.reference",
                    ".mw-headline-anchor", ".thumbcaption", ".thumb"]


def next_titles_page(session: requests.Session, api_url: str,
                      apcontinue: str | None) -> tuple[list[str], str | None]:
    """Fetch one alphabetical page of main-namespace titles via `list=allpages`.

    Returns (titles, next_apcontinue) -- next_apcontinue is None once the
    namespace has been fully walked.
    """
    params = {"action": "query", "list": "allpages", "apnamespace": 0,
              "aplimit": PAGE_BATCH_SIZE, "format": "json"}
    if apcontinue:
        params["apcontinue"] = apcontinue
    resp = get_with_retry(session, api_url, params=params, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    titles = [item["title"] for item in data["query"]["allpages"]]
    next_cursor = data.get("continue", {}).get("apcontinue")
    return titles, next_cursor


def load_cursor(out_dir: Path) -> str | None:
    cursor_path = out_dir / "allpages_cursor.txt"
    return cursor_path.read_text(encoding="utf-8").strip() if cursor_path.exists() else None


def save_cursor(out_dir: Path, cursor: str | None) -> None:
    (out_dir / "allpages_cursor.txt").write_text(cursor or "", encoding="utf-8")


def fetch_page_text(session: requests.Session, api_url: str, title: str) -> str | None:
    """Fetch a wiki page's rendered HTML and extract clean body text."""
    resp = get_with_retry(session, api_url, params={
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


def crawl(count: int, out_dir: Path, domain: str, file_prefix: str,
          api_path: str = "/w/api.php", wiki_path: str = "/wiki/") -> None:
    """Walk the main namespace alphabetically, saving accepted pages + a manifest.

    Skips titles already recorded in the manifest, so re-running resumes --
    and separately persists the allpages continuation cursor to
    `allpages_cursor.txt`, so a fresh run picks up further into the
    namespace instead of re-walking from the start (which would just
    re-hit already-seen titles for a while before reaching new ground).
    """
    api_url = f"https://{domain}{api_path}"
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
    cursor = load_cursor(out_dir)

    with open(manifest_path, "a", encoding="utf-8") as manifest:
        # Walk pages in alphabetical batches until `count` new pages are
        # accepted or the namespace runs out (cursor becomes None).
        while accepted < count:
            try:
                titles, next_cursor = next_titles_page(session, api_url, cursor)
            except requests.RequestException as e:
                print(f"[warn] listing page (cursor={cursor!r}): request failed ({e}); retrying in 30s")
                time.sleep(30)
                continue
            time.sleep(REQUEST_DELAY_SECONDS)
            # Passing cursor=None to next_titles_page means "start over from
            # the beginning" (that's how the API interprets a missing
            # apcontinue), so once we're truly at the end we must stop the
            # loop here rather than let it call next_titles_page again.
            reached_end = next_cursor is None
            cursor = next_cursor
            save_cursor(out_dir, cursor)

            new_titles = [t for t in titles if t not in seen_titles]
            for title in new_titles:
                if accepted >= count:
                    break
                seen_titles.add(title)

                try:
                    text = fetch_page_text(session, api_url, title)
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
                text_path = out_dir / f"{file_prefix}_{safe_name}_{h[:8]}.txt"
                text_path.write_text(text, encoding="utf-8")

                stats = word_char_stats(text)
                manifest.write(json.dumps({
                    "title": title, "source_url": f"https://{domain}{wiki_path}{title}",
                    "hash": h, **stats,
                }, ensure_ascii=False) + "\n")
                manifest.flush()

                accepted += 1
                if accepted % 25 == 0:
                    print(f"[progress] accepted={accepted}/{count}")

            if reached_end:
                print("[info] reached the end of the main namespace")
                break

    print(f"Done. accepted={accepted} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--domain", required=True,
                         help="Wiki domain, e.g. hi.wikipedia.org, ne.wikipedia.org, kavitakosh.org")
    parser.add_argument("--api-path", default="/w/api.php",
                         help="API entry point path; some non-Wikimedia wikis use a custom path (e.g. /kk/api.php)")
    parser.add_argument("--wiki-path", default="/wiki/",
                         help="Article URL path prefix, for the recorded source_url (e.g. /kk/)")
    args = parser.parse_args()
    # e.g. "wikipedia" from hi.wikipedia.org, "kavitakosh" from kavitakosh.org
    file_prefix = args.domain.split(".")[-2]
    crawl(args.count, args.out, args.domain, file_prefix, args.api_path, args.wiki_path)
