"""Intrinsic language-modeling metrics for Model L (Nepali): cross-entropy
loss, perplexity, and bits-per-byte (BPB), computed on a held-out split.

Unlike train.py's random-window sampling (fine for training batches, noisy
for an evaluation number), this exhaustively walks every non-overlapping
context-length window in the split exactly once, so the result is a
reproducible statistic over the whole split rather than a few random batches.

Usage:
    python nepali/eval/intrinsic_metrics.py \
        --checkpoint nepali/train/checkpoints/checkpoint_27999.pt \
        --config nepali/configs/model_l.json \
        --split-dir nepali/data/processed/bin \
        --text-dir nepali/data/processed/combined \
        --out report/phase2/nepali/intrinsic_metrics.json
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from transformer import GPTConfig, GPTLanguageModel  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from checkpoint import load_checkpoint  # noqa: E402

DTYPE = np.uint16  # must match train/dataset.py and train/prepare_data.py


@torch.no_grad()
def compute_intrinsic_metrics(
    model: GPTLanguageModel,
    bin_path: str,
    text_path: str,
    context_length: int,
    device: str,
    batch_size: int = 32,
) -> dict:
    """Exhaustively evaluate the model over bin_path's full token array in
    non-overlapping context_length windows (the final partial window, if any,
    is dropped -- at most context_length-1 tokens out of typically tens of
    millions, a negligible fraction).

    Returns cross-entropy (nats/token), perplexity (e^cross_entropy), and
    bits-per-byte -- BPB divides the same total negative log-likelihood
    (converted from nats to bits) by the held-out text's raw UTF-8 byte count
    instead of its token count, which is what makes it comparable between
    Model H and Model L despite their tokenizers having different fertility.
    """
    data = np.memmap(bin_path, dtype=DTYPE, mode="r")
    n_windows = (len(data) - 1) // context_length
    if n_windows == 0:
        raise ValueError(f"{bin_path} has too few tokens for context_length={context_length}")

    model.eval()
    total_nll = 0.0  # sum (not mean) of per-token negative log-likelihood, in nats
    total_tokens = 0

    window_starts = list(range(0, n_windows * context_length, context_length))
    n_batches = math.ceil(len(window_starts) / batch_size)
    # Print roughly 20 times over the whole run (not every batch -- a large
    # split can be thousands of batches) so a slow-but-working run is
    # distinguishable from a stuck one instead of printing nothing until the
    # very end, which on CPU can be tens of minutes of silence.
    print_every = max(1, n_batches // 20)

    for batch_idx, i in enumerate(range(0, len(window_starts), batch_size)):
        batch_starts = window_starts[i : i + batch_size]
        xs = np.stack([data[s : s + context_length] for s in batch_starts]).astype(np.int64)
        ys = np.stack([data[s + 1 : s + 1 + context_length] for s in batch_starts]).astype(np.int64)
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)

        logits, _ = model(x)
        # sum reduction, not mean: lets us divide by our own exact token count
        # at the end rather than let a smaller final batch skew a running average
        nll = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum"
        )
        total_nll += nll.item()
        total_tokens += y.numel()

        if batch_idx % print_every == 0 or batch_idx == n_batches - 1:
            pct = 100 * (batch_idx + 1) / n_batches
            running_ppl = math.exp(total_nll / total_tokens)
            print(f"  ...batch {batch_idx + 1}/{n_batches} ({pct:.1f}%), running perplexity {running_ppl:.2f}", flush=True)

    cross_entropy_nats = total_nll / total_tokens
    perplexity = math.exp(cross_entropy_nats)

    text_bytes = os.path.getsize(text_path)
    bits_per_byte = (total_nll / math.log(2)) / text_bytes

    return {
        "cross_entropy_nats": cross_entropy_nats,
        "perplexity": perplexity,
        "bits_per_byte": bits_per_byte,
        "total_tokens_evaluated": total_tokens,
        "total_bytes": text_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split-dir", required=True, help="dir with val.bin/test.bin")
    parser.add_argument("--text-dir", required=True, help="dir with val.txt/test.txt (for byte counts)")
    parser.add_argument("--out", required=True, help="path to write the results JSON")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    config = GPTConfig.from_json(args.config)
    model = GPTLanguageModel(config).to(args.device)
    load_checkpoint(args.checkpoint, model, map_location=args.device)
    print(f"loaded {args.checkpoint}")

    results = {}
    for split in ("val", "test"):
        bin_path = os.path.join(args.split_dir, f"{split}.bin")
        text_path = os.path.join(args.text_dir, f"{split}.txt")
        metrics = compute_intrinsic_metrics(
            model, bin_path, text_path, config.context_length, args.device, args.batch_size
        )
        results[split] = metrics
        print(
            f"{split}: cross-entropy {metrics['cross_entropy_nats']:.4f} nats/token, "
            f"perplexity {metrics['perplexity']:.2f}, BPB {metrics['bits_per_byte']:.4f}"
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
