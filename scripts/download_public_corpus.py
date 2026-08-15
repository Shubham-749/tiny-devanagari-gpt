"""Download public-corpus text for one language via Hugging Face `datasets`.

This covers the "public corpora" side of each language's dataset (the
assignment explicitly permits using sources like Hugging Face for this part;
only the >=20% manual-collection requirement must come from the scrape_*.py
scripts instead). Streams the dataset rather than downloading it whole, and
stops once a character budget is reached -- exact token counts are only
knowable after Phase 1's tokenizer is trained, so this uses characters as a
cheap proxy (Devanagari text averages roughly 2-3 chars/token for common
BPE vocab sizes, so target_chars should be set well above the token target).

Not run as part of building this pipeline (needs `pip install datasets` and
downloads real bulk data) -- intended to be run by the student on Colab or
wherever the full pretraining corpus will actually be assembled.

Usage:
    python download_public_corpus.py --dataset cc100 --lang hi \
        --target-chars 2500000000 --out ../hindi/data/raw/cc100
    python download_public_corpus.py --dataset cc100 --lang ne \
        --target-chars 2500000000 --out ../nepali/data/raw/cc100
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_utils import content_hash, is_mostly_devanagari, normalize_unicode, word_char_stats

SHARD_SIZE_DOCS = 5000  # docs per output file, keeps individual files manageable


def download(dataset_name: str, lang: str, target_chars: int, out_dir: Path) -> None:
    """Stream `dataset_name`'s `lang` config, saving cleaned docs until target_chars chars are collected."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    ds = load_dataset(dataset_name, lang=lang, split="train", streaming=True)

    total_chars = 0
    accepted = 0
    seen_hashes = set()
    shard_idx = 0
    shard_lines = []

    def flush_shard():
        nonlocal shard_idx, shard_lines
        if not shard_lines:
            return
        path = out_dir / f"{dataset_name}_{lang}_shard{shard_idx:05d}.jsonl"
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
                print(f"[progress] accepted={accepted} total_chars={total_chars:,} / {target_chars:,}")

            if total_chars >= target_chars:
                break

        flush_shard()

    print(f"Done. accepted={accepted} total_chars={total_chars:,} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="cc100", help="HF dataset name (e.g. cc100)")
    parser.add_argument("--lang", required=True, help="Language config, e.g. 'hi' or 'ne'")
    parser.add_argument("--target-chars", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    download(args.dataset, args.lang, args.target_chars, args.out)
