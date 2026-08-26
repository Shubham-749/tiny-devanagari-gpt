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


def _read_next_chunk(f, chunk_bytes: int):
    """f is a binary file object. Reads at least chunk_bytes, extended to the
    next newline so a chunk never ends mid-line -- and therefore never
    mid-multibyte UTF-8 character either, since '\\n' (0x0A) can't appear as a
    UTF-8 continuation byte (those are always 0x80-0xBF). Each chunk's start
    position is always right after a previous chunk's trailing '\\n' (or byte
    0 for the first chunk), so the whole accumulated buffer is always a clean,
    independently-decodable span. Returns the decoded str, or None at EOF.
    """
    buf = f.read(chunk_bytes)
    if not buf:
        return None
    while not buf.endswith(b"\n"):
        extra = f.readline()
        if not extra:
            break
        buf += extra
    return buf.decode("utf-8")


def tokenize_split(sp: spm.SentencePieceProcessor, text_path: str, out_path: str) -> int:
    """Tokenize one text file in bounded-memory chunks and append token ids to
    out_path as a raw uint16 binary array. Returns the total token count.

    Reading the whole file and tokenizing it in one call is what a ~500M-token
    corpus (several GB of text) needs tens of GB of RAM for -- the input
    string, SentencePiece's internal state, and the resulting Python int list
    are each independently that large. Streaming fixed-size chunks keeps peak
    memory bounded by CHUNK_BYTES regardless of total corpus size.

    Reads in binary mode, not text mode: text-mode file objects disable
    tell() once you've called readlines()/iterated them (an implementation
    detail of CPython's io module -- "telling position disabled by next()
    call"), which breaks the resume mechanism below. Binary-mode tell()/
    seek() are plain, always-valid byte offsets, so chunking is done manually
    via _read_next_chunk() instead of readlines().

    Resumable: after each chunk, the input file's byte position and running
    token count are written to a sidecar out_path + '.progress' file, and the
    .bin file is flushed. If this process dies mid-run (e.g. a Kaggle session
    disconnect), the next call finds that sidecar and resumes from exactly
    that byte offset instead of restarting the whole split -- added after
    tokenizing a ~4.4GB split (tens of minutes of work) got interrupted twice
    by session drops with no way to continue except redoing it from 0% each
    time. A out_path + '.done' marker written on completion makes re-running
    an already-finished split a no-op.
    """
    done_path = out_path + ".done"
    progress_path = out_path + ".progress"
    total_bytes = os.path.getsize(text_path)

    if os.path.exists(done_path):
        total_tokens = os.path.getsize(out_path) // np.dtype(DTYPE).itemsize
        print(f"{out_path} already fully tokenized ({total_tokens:,} tokens) -- skipping")
        return total_tokens

    resume_pos = 0
    total_tokens = 0
    mode = "wb"
    if os.path.exists(progress_path):
        with open(progress_path) as pf:
            resume_pos, total_tokens = (int(x) for x in pf.read().split())
        mode = "ab"
        pct = 100 * resume_pos / total_bytes if total_bytes else 100
        print(f"resuming {out_path} from {resume_pos / 1e6:,.0f}MB / {total_bytes / 1e6:,.0f}MB ({pct:.1f}%), {total_tokens:,} tokens already written")

    with open(text_path, "rb") as in_f, open(out_path, mode) as out_f:
        if resume_pos:
            in_f.seek(resume_pos)
        while True:
            chunk_text = _read_next_chunk(in_f, CHUNK_BYTES)
            if chunk_text is None:
                break
            ids = sp.encode(chunk_text, out_type=int)
            np.array(ids, dtype=DTYPE).tofile(out_f)
            out_f.flush()
            total_tokens += len(ids)

            pos = in_f.tell()
            with open(progress_path, "w") as pf:
                pf.write(f"{pos} {total_tokens}")

            pct = 100 * pos / total_bytes if total_bytes else 100
            print(f"  ...{pos / 1e6:,.0f}MB / {total_bytes / 1e6:,.0f}MB ({pct:.1f}%), {total_tokens:,} tokens so far", flush=True)

    with open(done_path, "w") as f:
        f.write(str(total_tokens))
    os.remove(progress_path)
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
