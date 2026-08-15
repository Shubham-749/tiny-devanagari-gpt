"""Manual-collection scraper for Hindi: Press Information Bureau (pib.gov.in) releases.

PIB publishes government press releases in Hindi at a stable per-release URL,
`https://pib.gov.in/PressReleasePage.aspx?PRID=<id>`, independent of any
session state. Release IDs (PRIDs) are a roughly-increasing integer counter
shared across all PIB languages/regions/editions, so we crawl a contiguous
PRID range and keep only releases whose body text is predominantly Devanagari.

pib.gov.in's robots.txt (checked 2026-08-15) sets no Disallow rules, so this
crawl pattern is permitted. In practice the site sits behind an Akamai WAF
that rate-limits scripted traffic well below what robots.txt implies: a
burst of ~30 requests a few seconds apart triggered a temporary 403 block,
while single, well-spaced requests returned 200 normally. Rather than try to
evade that (rotating headers/IPs, etc.), this script just goes slow: a long
default per-request delay, and a hard stop (not a retry loop) if the server
starts returning 403s, so a run never hammers a blocking server. Expect this
source to yield at most a few hundred releases per hour; treat it as a
supplement to Hindi Wikisource (data/raw/scrape_hi_wikisource.py), not the
primary manual-collection source.

Usage:
    python scrape_pib_hindi.py --start 2300002 --count 2000 --out data/raw/pib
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

BASE_URL = "https://pib.gov.in/PressReleasePage.aspx"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (research-scraper for LMA course project; "
        "contact: shubhampaliwal3202@gmail.com)"
    )
}
REQUEST_DELAY_SECONDS = 3.0


class BlockedError(Exception):
    """Raised when the server returns 403, signalling the crawl should stop."""


def fetch_release(session: requests.Session, prid: int) -> dict | None:
    """Fetch and parse a single PIB press release page by its PRID.

    Returns a dict with ministry/title/date/body, or None if the PRID does
    not correspond to a valid Hindi-script release. Raises BlockedError on a
    403 response so the caller can stop the crawl rather than keep hammering
    a server that has started rate-limiting us.
    """
    resp = session.get(BASE_URL, params={"PRID": prid}, headers=HEADERS, timeout=20)
    if resp.status_code == 403:
        raise BlockedError(f"PRID {prid}: got 403 (rate-limited by WAF)")
    if resp.status_code != 200:
        return None

    soup = BeautifulSoup(resp.text, "html.parser")
    body_el = soup.find(id="PdfDiv")
    if body_el is None:
        return None

    body = normalize_unicode(body_el.get_text(separator=" ", strip=True))
    if len(body) < 200 or not is_mostly_devanagari(body):
        return None

    title_el = soup.find(id="Titleh2")
    ministry_el = soup.find(id="MinistryName")
    date_el = soup.find(id="PrDateTime")

    return {
        "prid": prid,
        "ministry": normalize_unicode(ministry_el.get_text(strip=True)) if ministry_el else "",
        "title": normalize_unicode(title_el.get_text(strip=True)) if title_el else "",
        "date_raw": normalize_unicode(date_el.get_text(strip=True)) if date_el else "",
        "body": body,
        "source_url": f"{BASE_URL}?PRID={prid}",
    }


def crawl(start: int, count: int, out_dir: Path) -> None:
    """Crawl `count` PRIDs counting down from `start`, saving accepted releases.

    Writes one .txt file per accepted release plus a manifest.jsonl with
    metadata, and skips PRIDs already present in the manifest (resumable).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    seen_prids = set()
    seen_hashes = set()
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                seen_prids.add(rec["prid"])
                seen_hashes.add(rec["hash"])

    session = requests.Session()
    accepted, checked = 0, 0

    with open(manifest_path, "a", encoding="utf-8") as manifest:
        prid = start
        while checked < count:
            checked += 1
            prid -= 1
            if prid in seen_prids:
                continue

            try:
                release = fetch_release(session, prid)
            except BlockedError as e:
                print(f"[stop] {e}; stopping crawl instead of retrying against a block")
                break
            except requests.RequestException as e:
                print(f"[warn] PRID {prid}: request failed ({e}); backing off")
                time.sleep(10)
                continue

            time.sleep(REQUEST_DELAY_SECONDS)

            if release is None:
                continue

            h = content_hash(release["body"])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            text_path = out_dir / f"pib_{prid}.txt"
            text_path.write_text(release["body"], encoding="utf-8")

            stats = word_char_stats(release["body"])
            manifest.write(json.dumps({
                "prid": prid,
                "ministry": release["ministry"],
                "title": release["title"],
                "date_raw": release["date_raw"],
                "source_url": release["source_url"],
                "hash": h,
                **stats,
            }, ensure_ascii=False) + "\n")
            manifest.flush()

            accepted += 1
            if accepted % 25 == 0:
                print(f"[progress] checked={checked} accepted={accepted} last_prid={prid}")

    print(f"Done. checked={checked} accepted={accepted} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True,
                         help="PRID to start counting down from (use a recent known-valid PRID)")
    parser.add_argument("--count", type=int, default=1000,
                         help="Number of PRIDs to check (not all will be accepted)")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "pib")
    args = parser.parse_args()
    crawl(args.start, args.count, args.out)
