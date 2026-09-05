"""Pretrained-vs-finetuned attention comparison on comparative-reasoning
prompts (Model L / Nepali).

Reuses eval/attention_analysis.py's attention-extraction, entropy, distance,
and heatmap helpers (imported, not duplicated) but points them at the
synthetic reasoning prompts instead of general held-out corpus text, and
runs each one through *both* the pretrained and the finetuned checkpoint so
the two can be compared directly -- the Phase 3 requirement this script
covers.

Usage:
    python nepali/finetune/attention_compare.py \
        --pretrained-checkpoint nepali/train/checkpoints/checkpoint_28000.pt \
        --finetuned-checkpoint nepali/finetune/checkpoints/checkpoint_560.pt \
        --config nepali/configs/model_l.json --tokenizer nepali/tokenizer/nepali_bpe.model \
        --data-dir nepali/data/processed/reasoning --out-dir report/phase3/nepali/attention
"""

import argparse
import json
import os
import sys

import sentencepiece as spm
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from transformer import GPTConfig, GPTLanguageModel  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from checkpoint import load_checkpoint  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from attention_analysis import (  # noqa: E402
    compute_attention_entropy,
    compute_mean_attention_distance,
    get_all_layer_attention,
    plot_attention_heatmap,
)


def pick_example_prompts(jsonl_path: str, n_per_tier: int = 1) -> list:
    """Grab a few real reasoning prompts, one per tier where possible, so the
    heatmap comparison covers pairwise/transitive/numeric reasoning rather
    than just one flavor of prompt."""
    by_tier: dict[int, list[str]] = {}
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            bucket = by_tier.setdefault(record["tier"], [])
            if len(bucket) < n_per_tier:
                bucket.append(record["prompt"])
    examples = []
    for tier in sorted(by_tier):
        examples.extend(by_tier[tier])
    return examples


def load_model(config: GPTConfig, checkpoint_path: str, device: str) -> GPTLanguageModel:
    model = GPTLanguageModel(config).to(device)
    load_checkpoint(checkpoint_path, model, map_location=device)
    model.eval()
    return model


@torch.no_grad()
def entropy_distance_over_prompts(model: GPTLanguageModel, sp: spm.SentencePieceProcessor,
                                   prompts: list, device: str, n_layer: int, n_head: int) -> list:
    """Average entropy/mean-attention-distance per (layer, head) over a list
    of variable-length prompts. Unlike attention_analysis.py's fixed-length
    random-window batching (built for a continuous pretraining corpus),
    reasoning prompts are short and vary in length, so this runs one prompt
    at a time (batch size 1) and averages the per-prompt results afterward --
    simpler than padding/masking for a dataset this small.
    """
    per_layer_head = {(layer, head): [] for layer in range(n_layer) for head in range(n_head)}
    for prompt in prompts:
        ids = sp.encode(prompt, out_type=int)[:512]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        layer_attn = get_all_layer_attention(model, idx)
        for layer_idx, attn in enumerate(layer_attn):
            entropy = compute_attention_entropy(attn).cpu().tolist()
            distance = compute_mean_attention_distance(attn).cpu().tolist()
            for head_idx in range(n_head):
                per_layer_head[(layer_idx, head_idx)].append((entropy[head_idx], distance[head_idx]))

    summary = []
    for (layer_idx, head_idx), values in per_layer_head.items():
        entropies, distances = zip(*values)
        summary.append(
            {
                "layer": layer_idx, "head": head_idx,
                "entropy_nats": sum(entropies) / len(entropies),
                "mean_attention_distance": sum(distances) / len(distances),
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained-checkpoint", required=True)
    parser.add_argument("--finetuned-checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--data-dir", required=True, help="dir with test_a.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-per-tier", type=int, default=1)
    parser.add_argument("--n-stat-prompts", type=int, default=100)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
    )
    args = parser.parse_args()

    config = GPTConfig.from_json(args.config)
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)

    checkpoints = {"pretrained": args.pretrained_checkpoint, "finetuned": args.finetuned_checkpoint}
    models = {name: load_model(config, path, args.device) for name, path in checkpoints.items()}
    print(f"loaded pretrained ({args.pretrained_checkpoint}) and finetuned ({args.finetuned_checkpoint})")

    # --- heatmaps: same reasoning prompts, early + late layer, both checkpoints ---
    examples = pick_example_prompts(os.path.join(args.data_dir, "test_a.jsonl"), n_per_tier=args.n_per_tier)
    early_layer, late_layer = 0, config.n_layer - 1

    for ex_i, prompt in enumerate(examples):
        ids = sp.encode(prompt, out_type=int)[: config.context_length]
        pieces = [sp.id_to_piece(i) for i in ids]
        idx = torch.tensor([ids], dtype=torch.long, device=args.device)

        for model_name, model in models.items():
            layer_attn = get_all_layer_attention(model, idx)
            for layer_idx, layer_name in ((early_layer, "early"), (late_layer, "late")):
                attn = layer_attn[layer_idx][0]  # (n_head, T, T)
                for head_idx in range(config.n_head):
                    out_path = os.path.join(
                        args.out_dir,
                        f"heatmap_ex{ex_i}_{model_name}_{layer_name}layer{layer_idx}_head{head_idx}.png",
                    )
                    plot_attention_heatmap(
                        attn[head_idx].cpu().numpy(),
                        title=f"Nepali {model_name} -- layer {layer_idx} ({layer_name}), head {head_idx}\n\"{prompt[:60]}\"",
                        out_path=out_path,
                        tick_labels=pieces,
                    )
        print(f"example {ex_i}: \"{prompt}\" -> pretrained + finetuned heatmaps written")

    # --- entropy + mean attention distance over many reasoning prompts, both checkpoints ---
    with open(os.path.join(args.data_dir, "test_a.jsonl"), encoding="utf-8") as f:
        stat_prompts = [json.loads(line)["prompt"] for line in f][: args.n_stat_prompts]

    comparison = {}
    for model_name, model in models.items():
        summary = entropy_distance_over_prompts(model, sp, stat_prompts, args.device, config.n_layer, config.n_head)
        comparison[model_name] = summary

    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "entropy_distance_comparison.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    print(f"wrote {summary_path}")

    print("\nper-layer average entropy (nats) / mean attention distance, pretrained -> finetuned:")
    for layer_idx in range(config.n_layer):
        line = f"  layer {layer_idx}: "
        parts = []
        for model_name in ("pretrained", "finetuned"):
            rows = [r for r in comparison[model_name] if r["layer"] == layer_idx]
            avg_entropy = sum(r["entropy_nats"] for r in rows) / len(rows)
            avg_distance = sum(r["mean_attention_distance"] for r in rows) / len(rows)
            parts.append(f"{model_name}: entropy {avg_entropy:.3f}, distance {avg_distance:.2f}")
        print(line + " | ".join(parts))


if __name__ == "__main__":
    main()
