"""Process a locally-downloaded fineweb-2 parquet file into our raw-source format.

Why this exists instead of just using download_public_corpus.py: fineweb-2's
streaming API (via `datasets`, row-by-row over HTTP) measured at ~2s/row on
this network -- far too slow to reach hundreds of millions of characters
before the deadline. Downloading the underlying parquet file directly
(bulk HTTP transfer, ~2.1MB/s measured, so ~38min for one 4.84GB file) and
then reading it locally with pyarrow is dramatically faster since there's no
per-row network round-trip once the file is on disk.

Produces the same output shape download_public_corpus.py does (sharded
.jsonl files with a "text" field + a manifest.jsonl), so build_corpus.py
can load it as a public source without any changes.

Usage:
    python process_fineweb_parquet.py --parquet-file /tmp/fineweb_raw/hindi/data/hin_Deva/train/000_00000.parquet \
        --dataset-name HuggingFaceFW/fineweb-2 --target-chars 1700000000 \
        --exclude-manifest ../hindi/data/raw/wikisource/manifest.jsonl [...] \
        --out ../hindi/data/raw/fineweb2
"""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_utils import content_hash, is_mostly_devanagari, normalize_unicode, word_char_stats
from download_public_corpus import load_manual_hashes

SHARD_SIZE_DOCS = 5000


def process(parquet_file: Path, dataset_name: str, target_chars: int, out_dir: Path,
            exclude_hashes: set[str] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    file_safe_name = dataset_name.replace("/", "__")

    manual_hashes = set(exclude_hashes or ())
    seen_hashes = set(manual_hashes)

    total_chars = 0
    accepted = 0
    skipped_manual_overlap = 0
    shard_idx = 0
    shard_lines = []

    def flush_shard():
        nonlocal shard_idx, shard_lines
        if not shard_lines:
            return
        path = out_dir / f"{file_safe_name}_shard{shard_idx:05d}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(shard_lines))
        shard_idx += 1
        shard_lines = []

    pf = pq.ParquetFile(parquet_file)
    print(f"Parquet file has {pf.metadata.num_rows:,} rows in {pf.num_row_groups} row groups")

    with open(manifest_path, "a", encoding="utf-8") as manifest:
        done = False
        for batch in pf.iter_batches(columns=["text"], batch_size=2000):
            if done:
                break
            for text in batch.column("text").to_pylist():
                text = normalize_unicode(text or "")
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
                    print(f"[progress] accepted={accepted:,} total_chars={total_chars:,} / {target_chars:,} "
                          f"(skipped {skipped_manual_overlap} manual-overlap)")

                if total_chars >= target_chars:
                    done = True
                    break

        flush_shard()

    print(f"Done. accepted={accepted:,} total_chars={total_chars:,} "
          f"skipped_manual_overlap={skipped_manual_overlap} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-file", type=Path, required=True)
    parser.add_argument("--dataset-name", default="HuggingFaceFW/fineweb-2")
    parser.add_argument("--target-chars", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    args = parser.parse_args()

    exclude_hashes = load_manual_hashes(args.exclude_manifest)
    print(f"Excluding {len(exclude_hashes):,} manually-collected content hashes from this pull.")
    process(args.parquet_file, args.dataset_name, args.target_chars, args.out, exclude_hashes)
