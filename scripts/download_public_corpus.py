"""Download public-corpus text for one language via Hugging Face `datasets`.

This covers the "public corpora" side of each language's dataset (the
assignment explicitly permits using sources like Hugging Face for this part;
only the >=20% manual-collection requirement must come from the scrape_*.py
scripts instead). Streams the dataset rather than downloading it whole, and
stops once a character budget is reached -- exact token counts are only
knowable after Phase 1's tokenizer is trained, so this uses characters as a
cheap proxy (Devanagari text averages roughly 2-3 chars/token for common
BPE vocab sizes, so target_chars should be set well above the token target).

Default source is HuggingFaceFW/fineweb-2 (configs hin_Deva / npi_Deva) --
verified working 2026-08-17. The originally-planned `cc100` no longer loads
under current `datasets` versions (its legacy loading-script format was
dropped), and `oscar-corpus/OSCAR-2301` requires gated authentication;
fineweb-2 is a modern Parquet-based dataset with no such issues and covers
both Hindi and Nepali.

Usage:
    python download_public_corpus.py --lang hin_Deva \
        --target-chars 2500000000 --out ../hindi/data/raw/fineweb2
    python download_public_corpus.py --lang npi_Deva \
        --target-chars 2500000000 --out ../nepali/data/raw/fineweb2
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_utils import content_hash, is_mostly_devanagari, normalize_unicode, word_char_stats

SHARD_SIZE_DOCS = 5000  # docs per output file, keeps individual files manageable


def load_manual_hashes(manual_manifest_paths: list[Path]) -> set[str]:
    """Load content hashes already collected manually, to exclude exact overlap
    from the public download (e.g. fineweb-2 may itself include Wikipedia-derived
    text that duplicates what our own Wikipedia scraper already gathered)."""
    hashes = set()
    for path in manual_manifest_paths:
        if not path.exists():
            continue
        for line in open(path, encoding="utf-8"):
            rec = json.loads(line)
            if "hash" in rec:
                hashes.add(rec["hash"])
    return hashes


def download(dataset_name: str, lang: str, target_chars: int, out_dir: Path,
             exclude_hashes: set[str] | None = None) -> None:
    """Stream `dataset_name`'s `lang` config, saving cleaned docs until target_chars chars are collected.

    `exclude_hashes` (typically our manually-collected corpus's content hashes)
    are skipped on sight, so the public pull can't silently re-count text we
    already gathered manually as if it were new/different data.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    # dataset_name may contain "/" (e.g. "HuggingFaceFW/fineweb-2"), which isn't
    # valid inside a single filename component.
    file_safe_name = dataset_name.replace("/", "__")

    ds = load_dataset(dataset_name, name=lang, split="train", streaming=True)

    total_chars = 0
    accepted = 0
    skipped_manual_overlap = 0
    manual_hashes = set(exclude_hashes or ())
    seen_hashes = set(manual_hashes)
    shard_idx = 0
    shard_lines = []

    def flush_shard():
        nonlocal shard_idx, shard_lines
        if not shard_lines:
            return
        path = out_dir / f"{file_safe_name}_{lang}_shard{shard_idx:05d}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(shard_lines))
        shard_idx += 1
        shard_lines = []

    with open(manifest_path, "a", encoding="utf-8") as manifest:
        for example in ds:
            text = normalize_unicode(example.get("text", ""))
            if len(text) < 100 or not is_mostly_devanagari(text):
                continue
            h = content_hash(text)
            if h in manual_hashes:
                skipped_manual_overlap += 1
                continue
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            shard_lines.append(json.dumps({"text": text}, ensure_ascii=False))
            stats = word_char_stats(text)
            manifest.write(json.dumps({"hash": h, "source": dataset_name, **stats},
                                       ensure_ascii=False) + "\n")

            total_chars += stats["chars"]
            accepted += 1
            if len(shard_lines) >= SHARD_SIZE_DOCS:
                flush_shard()
                manifest.flush()
                print(f"[progress] accepted={accepted} total_chars={total_chars:,} / {target_chars:,} "
                      f"(skipped {skipped_manual_overlap} exact manual-overlap docs so far)")

            if total_chars >= target_chars:
                break

        flush_shard()

    print(f"Done. accepted={accepted} total_chars={total_chars:,} "
          f"skipped_manual_overlap={skipped_manual_overlap} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-2", help="HF dataset name")
    parser.add_argument("--lang", required=True,
                         help="Language config, e.g. 'hin_Deva' or 'npi_Deva' for fineweb-2")
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[],
                         help="Path to a manual-source manifest.jsonl to exclude by exact content hash "
                              "(repeatable, one per manual source)")
    parser.add_argument("--target-chars", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    exclude_hashes = load_manual_hashes(args.exclude_manifest)
    print(f"Excluding {len(exclude_hashes):,} manually-collected content hashes from this pull.")
    download(args.dataset, args.lang, args.target_chars, args.out, exclude_hashes)
