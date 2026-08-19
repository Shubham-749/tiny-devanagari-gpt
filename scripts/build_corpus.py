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

Writes to --out-dir, kept in three clearly separate subfolders rather than
one merged blob -- so the manual-vs-public split (and the required >=20%
manual floor) is something you can literally point at in a folder listing,
not just a number buried in a stats file:
  - manual/    -- only manually-collected docs (train/val/test.txt + stats.md)
  - public/    -- only downloaded public-corpus docs (same layout)
  - combined/  -- the union of both (this is what tokenizer training /
                  Phase 2 pretraining actually consumes)
  - docs.jsonl -- every kept document with its source/origin/split, for
    provenance and re-splitting later without re-scraping.
  - stats.md   -- top-level summary (manual vs public fraction, totals)

Split assignment (train/val/test) is computed once, globally, so a given
document lands in the same split whether you look at it via manual/,
public/, or combined/.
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


def write_bucket(docs: list[dict], bucket_dir: Path, label: str, write_text: bool = True) -> dict:
    """Write stats.md (+ train/val/test.txt if write_text) for one bucket.

    write_text=False computes and reports stats without duplicating the
    actual text to disk -- used for the "combined" bucket, whose content is
    just manual+public concatenated, so persisting a third full copy would
    triple storage for no benefit. Regenerate it on demand instead:
        cat manual/train.txt public/train.txt > combined_train.txt

    Returns the stats dict so the caller can fold it into the top-level summary.
    """
    bucket_dir.mkdir(parents=True, exist_ok=True)
    stats = compute_stats(docs)

    if write_text:
        split_files = {split: open(bucket_dir / f"{split}.txt", "w", encoding="utf-8")
                       for split in ("train", "val", "test")}
        for doc in docs:
            split_files[doc["split"]].write(doc["text"] + DOC_SEPARATOR)
        for f in split_files.values():
            f.close()

    lines = [
        f"# Corpus statistics: {label}",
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

    (bucket_dir / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return stats


def write_outputs(docs: list[dict], out_dir: Path) -> dict:
    """Write the manual/, public/, and combined/ buckets, a provenance docs.jsonl,
    and a top-level summary stats.md. Returns the combined-bucket stats."""
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "docs.jsonl", "w", encoding="utf-8") as docs_f:
        for doc in docs:
            docs_f.write(json.dumps({
                "hash": doc["hash"], "source": doc["source"], "origin": doc["origin"],
                "split": doc["split"], "path": doc["path"], "chars": len(doc["text"]),
            }, ensure_ascii=False) + "\n")

    manual_docs = [d for d in docs if d["origin"] == "manual"]
    public_docs = [d for d in docs if d["origin"] == "public"]

    manual_stats = write_bucket(manual_docs, out_dir / "manual", "manual-only (>=20% requirement)")
    public_stats = write_bucket(public_docs, out_dir / "public", "public-only (downloaded corpora)")
    # No write_text here -- see write_bucket's docstring. combined/stats.md still
    # gets written (for the reported totals) but not a third copy of the text.
    combined_stats = write_bucket(docs, out_dir / "combined",
                                   "combined (manual + public, actual training input) "
                                   "-- text not duplicated here; see combined/README.txt",
                                   write_text=False)
    (out_dir / "combined" / "README.txt").write_text(
        "This bucket's text isn't duplicated on disk (manual/ and public/ already have it).\n"
        "To materialize the actual combined train/val/test files when needed "
        "(e.g. right before tokenizer training), run:\n\n"
        "  cat ../manual/train.txt ../public/train.txt > train.txt\n"
        "  cat ../manual/val.txt   ../public/val.txt   > val.txt\n"
        "  cat ../manual/test.txt  ../public/test.txt  > test.txt\n",
        encoding="utf-8",
    )

    lines = [
        "# Top-level corpus summary",
        "",
        "This corpus is kept in three separate folders so the manual-vs-public",
        "split is directly inspectable, not just a reported percentage:",
        "",
        "- `manual/`   -- only manually-collected documents",
        "- `public/`   -- only downloaded public-corpus documents",
        "- `combined/` -- the union of both; this is what the tokenizer and",
        "  Phase 2 pretraining actually consume",
        "",
        "| bucket | docs | chars | % of combined chars |",
        "|---|---|---|---|",
        f"| manual | {manual_stats['total_docs']:,} | {manual_stats['total_chars']:,} | "
        f"{manual_stats['total_chars']/combined_stats['total_chars']:.1%} |" if combined_stats['total_chars'] else "| manual | 0 | 0 | - |",
        f"| public | {public_stats['total_docs']:,} | {public_stats['total_chars']:,} | "
        f"{public_stats['total_chars']/combined_stats['total_chars']:.1%} |" if combined_stats['total_chars'] else "| public | 0 | 0 | - |",
        f"| **combined** | **{combined_stats['total_docs']:,}** | **{combined_stats['total_chars']:,}** | **100%** |",
        "",
        f"Manual-collection fraction (assignment requires >=20%): **{combined_stats['manual_fraction']:.1%}**",
    ]
    (out_dir / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return combined_stats


def cap_public_chars(docs: list[dict], public_max_chars: int) -> list[dict]:
    """Truncate the public-origin docs (keeping all manual docs) so total public
    chars doesn't exceed public_max_chars -- used to guarantee the manual
    fraction stays comfortably above the assignment's >=20% floor once public
    data is folded in (a large public pull can otherwise dilute it below the
    requirement even though nothing is "wrong" with the data itself)."""
    manual_docs = [d for d in docs if d["origin"] == "manual"]
    public_docs = [d for d in docs if d["origin"] == "public"]

    kept_public, running_chars = [], 0
    for doc in public_docs:
        n = len(doc["text"])
        if running_chars + n > public_max_chars:
            break
        kept_public.append(doc)
        running_chars += n

    print(f"Capped public docs: kept {len(kept_public)}/{len(public_docs)} "
          f"({running_chars:,}/{sum(len(d['text']) for d in public_docs):,} chars)")
    return manual_docs + kept_public


def main(raw_dir: Path, out_dir: Path, manual_sources: list[str], public_sources: list[str],
         val_frac: float, test_frac: float, seed: int, public_max_chars: int | None = None) -> None:
    docs = []
    for source in manual_sources:
        docs.extend(load_manual_source(raw_dir, source))
    for source in public_sources:
        docs.extend(load_public_source(raw_dir, source))

    print(f"Loaded {len(docs)} raw documents from {len(manual_sources) + len(public_sources)} sources")
    docs = clean_and_dedup(docs)
    print(f"Kept {len(docs)} after cleaning/dedup")

    if public_max_chars is not None:
        docs = cap_public_chars(docs, public_max_chars)

    split_docs(docs, val_frac, test_frac, seed)
    stats = write_outputs(docs, out_dir)

    print(f"Manual fraction: {stats['manual_fraction']:.1%} "
          f"(need >=20% per assignment requirements)")
    print(f"Wrote manual/, public/, combined/ + stats.md -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manual-sources", default="", help="Comma-separated source dir names")
    parser.add_argument("--public-sources", default="", help="Comma-separated source dir names")
    parser.add_argument("--val-frac", type=float, default=0.01)
    parser.add_argument("--test-frac", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--public-max-chars", type=int, default=None,
                         help="Cap total public-origin chars so manual fraction stays "
                              "comfortably above the >=20%% requirement")
    args = parser.parse_args()

    main(
        args.raw_dir, args.out_dir,
        [s for s in args.manual_sources.split(",") if s],
        [s for s in args.public_sources.split(",") if s],
        args.val_frac, args.test_frac, args.seed,
        args.public_max_chars,
    )
