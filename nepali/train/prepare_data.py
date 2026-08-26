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


CHUNK_BYTES = 50 * 1024 * 1024  # ~50MB of input text per tokenize call


def tokenize_split(sp: spm.SentencePieceProcessor, text_path: str, out_path: str) -> int:
    """Tokenize one text file in bounded-memory chunks and append token ids to
    out_path as a raw uint16 binary array. Returns the total token count.

    Reading the whole file and tokenizing it in one call is what a ~500M-token
    corpus (several GB of text) needs tens of GB of RAM for -- the input
    string, SentencePiece's internal state, and the resulting Python int list
    are each independently that large. Streaming fixed-size chunks keeps peak
    memory bounded by CHUNK_BYTES regardless of total corpus size.

    f.readlines(CHUNK_BYTES) reads until *at least* CHUNK_BYTES have been
    read, but never splits a line -- so each chunk boundary falls on a
    document boundary (documents are one per line in this corpus), not
    mid-document. SentencePiece encodes each chunk independently either way
    (it has no cross-call state), so this doesn't change tokenization
    quality, only how much text is held in memory at once.
    """
    total_bytes = os.path.getsize(text_path)
    bytes_read = 0
    total_tokens = 0
    with open(text_path, encoding="utf-8") as in_f, open(out_path, "wb") as out_f:
        while True:
            lines = in_f.readlines(CHUNK_BYTES)
            if not lines:
                break
            chunk_text = "".join(lines)
            ids = sp.encode(chunk_text, out_type=int)
            np.array(ids, dtype=DTYPE).tofile(out_f)
            total_tokens += len(ids)

            # UTF-8 byte length, not len(chunk_text) (Python str length counts
            # characters, not bytes) -- matters for Devanagari text where most
            # characters are multi-byte, so character count would understate
            # progress against total_bytes (which os.path.getsize reports in
            # bytes).
            bytes_read += len(chunk_text.encode("utf-8"))
            pct = 100 * bytes_read / total_bytes if total_bytes else 100
            print(f"  ...{bytes_read / 1e6:,.0f}MB / {total_bytes / 1e6:,.0f}MB ({pct:.1f}%), {total_tokens:,} tokens so far", flush=True)
    return total_tokens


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
