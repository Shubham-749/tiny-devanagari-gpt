"""Assemble one language's raw scraped/downloaded documents into a cleaned,
deduplicated, split corpus with reported statistics.

Generic across languages (no vocabulary/model logic), so it lives in
scripts/ and is invoked once per language:

    python build_corpus.py --raw-dir ../hindi/data/raw --out-dir ../hindi/data/processed \
        --manual-sources wikisource,pib --public-sources cc100

Expects, under --raw-dir, one subdirectory per source:
  - manual sources: `<source>/*.txt` files plus a `<source>/manifest.jsonl`
    (as written by the scrape_*.py scripts).
  - public sources: `<source>/*.jsonl` shard files with a `text` field
    (as written by download_public_corpus.py).

Writes to --out-dir:
  - train.txt / val.txt / test.txt: one document per line-delimited block,
    separated by a blank line, ready for tokenizer training / model input.
  - docs.jsonl: every kept document with its source/origin/split, for
    provenance and re-splitting later without re-scraping.
  - stats.md: corpus statistics report (sizes, sources, manual fraction)
    for the Phase 1 report.
"""
import argparse
import json
import random
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_utils import content_hash, is_mostly_devanagari, normalize_unicode, word_char_stats

MIN_DOC_CHARS = 200
DOC_SEPARATOR = "\n\n"


def load_manual_source(raw_dir: Path, source: str) -> list[dict]:
    """Load all .txt documents for one manually-collected source, tagged origin='manual'."""
    source_dir = raw_dir / source
    docs = []
    for txt_path in sorted(source_dir.glob("*.txt")):
        text = txt_path.read_text(encoding="utf-8")
        docs.append({"text": text, "source": source, "origin": "manual", "path": str(txt_path)})
    return docs


def load_public_source(raw_dir: Path, source: str) -> list[dict]:
    """Load all documents from a downloaded public-corpus source, tagged origin='public'."""
    source_dir = raw_dir / source
    docs = []
    for shard_path in sorted(source_dir.glob("*.jsonl")):
        if shard_path.name == "manifest.jsonl":
            continue
        with open(shard_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                docs.append({"text": rec["text"], "source": source, "origin": "public",
                             "path": str(shard_path)})
    return docs


def clean_and_dedup(docs: list[dict]) -> list[dict]:
    """Normalize, script-filter, and drop exact-duplicate documents (global, across sources)."""
    seen_hashes = set()
    kept = []
    for doc in docs:
        text = normalize_unicode(doc["text"])
        if len(text) < MIN_DOC_CHARS or not is_mostly_devanagari(text):
            continue
        h = content_hash(text)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        doc["text"] = text
        doc["hash"] = h
        kept.append(doc)
    return kept


def split_docs(docs: list[dict], val_frac: float, test_frac: float, seed: int) -> None:
    """Assign each doc a 'split' field in place: train/val/test, shuffled with a fixed seed."""
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    n = len(docs)
    n_val = int(n * val_frac)
    n_test = int(n * test_frac)
    val_idx = set(order[:n_val])
    test_idx = set(order[n_val:n_val + n_test])
    for i, doc in enumerate(docs):
        if i in val_idx:
            doc["split"] = "val"
        elif i in test_idx:
            doc["split"] = "test"
        else:
            doc["split"] = "train"


def compute_stats(docs: list[dict]) -> dict:
    """Aggregate size/source/manual-vs-public statistics over the kept documents."""
    stats = {
        "total_docs": len(docs),
        "total_chars": 0,
        "total_words": 0,
        "by_split": {},
        "by_source": {},
        "manual_chars": 0,
        "public_chars": 0,
    }
    for doc in docs:
        s = word_char_stats(doc["text"])
        stats["total_chars"] += s["chars"]
        stats["total_words"] += s["words"]
        stats["by_split"].setdefault(doc["split"], {"docs": 0, "chars": 0})
        stats["by_split"][doc["split"]]["docs"] += 1
        stats["by_split"][doc["split"]]["chars"] += s["chars"]
        stats["by_source"].setdefault(doc["source"], {"docs": 0, "chars": 0})
        stats["by_source"][doc["source"]]["docs"] += 1
        stats["by_source"][doc["source"]]["chars"] += s["chars"]
        if doc["origin"] == "manual":
            stats["manual_chars"] += s["chars"]
        else:
            stats["public_chars"] += s["chars"]

    total = stats["manual_chars"] + stats["public_chars"]
    stats["manual_fraction"] = stats["manual_chars"] / total if total else 0.0
    return stats


def write_outputs(docs: list[dict], out_dir: Path, stats: dict) -> None:
    """Write train/val/test text files, a provenance docs.jsonl, and a stats.md report."""
    out_dir.mkdir(parents=True, exist_ok=True)

    split_files = {split: open(out_dir / f"{split}.txt", "w", encoding="utf-8")
                   for split in ("train", "val", "test")}
    with open(out_dir / "docs.jsonl", "w", encoding="utf-8") as docs_f:
        for doc in docs:
            split_files[doc["split"]].write(doc["text"] + DOC_SEPARATOR)
            docs_f.write(json.dumps({
                "hash": doc["hash"], "source": doc["source"], "origin": doc["origin"],
                "split": doc["split"], "path": doc["path"], "chars": len(doc["text"]),
            }, ensure_ascii=False) + "\n")
    for f in split_files.values():
        f.close()

    lines = [
        "# Corpus statistics",
        "",
        f"- Total documents: {stats['total_docs']:,}",
        f"- Total characters: {stats['total_chars']:,}",
        f"- Total words (whitespace-split): {stats['total_words']:,}",
        f"- Manual-collection fraction (by chars): {stats['manual_fraction']:.1%}",
        "",
        "## By split",
        "",
        "| split | docs | chars |",
        "|---|---|---|",
    ]
    for split, s in stats["by_split"].items():
        lines.append(f"| {split} | {s['docs']:,} | {s['chars']:,} |")
    lines += ["", "## By source", "", "| source | docs | chars |", "|---|---|---|"]
    for source, s in stats["by_source"].items():
        lines.append(f"| {source} | {s['docs']:,} | {s['chars']:,} |")

    (out_dir / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(raw_dir: Path, out_dir: Path, manual_sources: list[str], public_sources: list[str],
         val_frac: float, test_frac: float, seed: int) -> None:
    docs = []
    for source in manual_sources:
        docs.extend(load_manual_source(raw_dir, source))
    for source in public_sources:
        docs.extend(load_public_source(raw_dir, source))

    print(f"Loaded {len(docs)} raw documents from {len(manual_sources) + len(public_sources)} sources")
    docs = clean_and_dedup(docs)
    print(f"Kept {len(docs)} after cleaning/dedup")

    split_docs(docs, val_frac, test_frac, seed)
    stats = compute_stats(docs)
    write_outputs(docs, out_dir, stats)

    print(f"Manual fraction: {stats['manual_fraction']:.1%} "
          f"(need >=20% per assignment requirements)")
    print(f"Wrote train/val/test + stats.md -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manual-sources", default="", help="Comma-separated source dir names")
    parser.add_argument("--public-sources", default="", help="Comma-separated source dir names")
    parser.add_argument("--val-frac", type=float, default=0.01)
    parser.add_argument("--test-frac", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    main(
        args.raw_dir, args.out_dir,
        [s for s in args.manual_sources.split(",") if s],
        [s for s in args.public_sources.split(",") if s],
        args.val_frac, args.test_frac, args.seed,
    )
