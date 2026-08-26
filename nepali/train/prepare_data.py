"""Tokenize the Phase 1 processed Nepali corpus splits into flat binary token-id
arrays, so training reads fixed-length windows from a memory-mapped file
instead of re-tokenizing text on the fly.

Expects the Phase 1 layout: <split_dir>/{train,val,test}.txt (one document per
line or a flat text stream -- newline handling is left to how build_corpus.py
wrote these files in Phase 1; we tokenize the raw bytes as-is).

Usage:
    python nepali/train/prepare_data.py \
        --split-dir nepali/data/processed/combined \
        --tokenizer nepali/tokenizer/nepali_bpe.model \
        --out-dir nepali/data/processed/bin
"""

import argparse
import os

import numpy as np
import sentencepiece as spm

# vocab_size (10,000) fits comfortably in uint16 (max 65,535), so token ids are
# stored 2 bytes each instead of the 8 bytes a default numpy int would use --
# a 4x smaller file, which matters at ~500M-token corpus scale.
DTYPE = np.uint16


def tokenize_split(sp: spm.SentencePieceProcessor, text_path: str, out_path: str) -> int:
    """Tokenize one text file end-to-end and write token ids to out_path as a
    raw uint16 binary array. Returns the token count."""
    with open(text_path, encoding="utf-8") as f:
        text = f.read()

    ids = sp.encode(text, out_type=int)
    arr = np.array(ids, dtype=DTYPE)
    arr.tofile(out_path)
    return len(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", required=True, help="dir containing train.txt/val.txt/test.txt")
    parser.add_argument("--tokenizer", required=True, help="path to the trained .model file")
    parser.add_argument("--out-dir", required=True, help="where to write train.bin/val.bin/test.bin")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)

    for split in ("train", "val", "test"):
        text_path = os.path.join(args.split_dir, f"{split}.txt")
        if not os.path.exists(text_path):
            print(f"skip {split}: {text_path} not found")
            continue
        out_path = os.path.join(args.out_dir, f"{split}.bin")
        n_tokens = tokenize_split(sp, text_path, out_path)
        print(f"{split}: {n_tokens:,} tokens -> {out_path}")


if __name__ == "__main__":
    main()
