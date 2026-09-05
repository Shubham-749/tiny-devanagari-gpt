"""Pretrained-vs-finetuned accuracy on the synthetic reasoning test sets
(Model L / Nepali).

Greedily generates an answer for every prompt in test_a.jsonl (held-out
entity names) and test_b.jsonl (held-out phrasing templates -- see
scripts/reasoning_gen_lib.py's docstring for what these two splits isolate),
compares it to the ground-truth answer with exact string match, and reports
accuracy overall and broken down by reasoning tier. Run once against the
Phase 2 pretrained checkpoint and once against a finetuned checkpoint to get
the pretrained-vs-finetuned comparison the assignment asks for.

Usage:
    python nepali/finetune/eval_reasoning.py \
        --checkpoint nepali/train/checkpoints/checkpoint_28000.pt \
        --config nepali/configs/model_l.json --tokenizer nepali/tokenizer/nepali_bpe.model \
        --data-dir nepali/data/processed/reasoning --out report/phase3/nepali/reasoning_eval_pretrained.json

    python nepali/finetune/eval_reasoning.py \
        --checkpoint nepali/finetune/checkpoints/checkpoint_560.pt \
        --config nepali/configs/model_l.json --tokenizer nepali/tokenizer/nepali_bpe.model \
        --data-dir nepali/data/processed/reasoning --out report/phase3/nepali/reasoning_eval_finetuned.json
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


@torch.no_grad()
def generate_answer(model: GPTLanguageModel, sp: spm.SentencePieceProcessor, prompt: str,
                     device: str, max_new_tokens: int) -> str:
    """Greedily decode an answer for one prompt, stopping at the first <eos>."""
    bos_id, eos_id = sp.bos_id(), sp.eos_id()
    prompt_ids = [bos_id] + sp.encode(prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    out = model.generate(idx, max_new_tokens=max_new_tokens, do_sample=False)
    gen_ids = out[0, len(prompt_ids):].tolist()
    if eos_id in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(eos_id)]
    return sp.decode(gen_ids).strip()


def evaluate_split(model: GPTLanguageModel, sp: spm.SentencePieceProcessor, jsonl_path: str,
                    device: str, max_new_tokens: int, n_examples_to_save: int = 10) -> dict:
    """Run greedy generation over every example in jsonl_path and score exact match.

    Returns overall + per-tier accuracy, plus a handful of correct and
    incorrect predictions for qualitative error analysis in the report.
    """
    with open(jsonl_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    tier_stats: dict[int, list[int]] = {}  # tier -> [n_correct, n_total]
    correct_examples, incorrect_examples = [], []
    n_correct = 0

    for record in records:
        predicted = generate_answer(model, sp, record["prompt"], device, max_new_tokens)
        is_correct = predicted == record["answer"]
        n_correct += int(is_correct)

        tier = record["tier"]
        stats = tier_stats.setdefault(tier, [0, 0])
        stats[0] += int(is_correct)
        stats[1] += 1

        entry = {
            "prompt": record["prompt"], "expected": record["answer"], "predicted": predicted,
            "tier": tier, "template_id": record["template_id"],
        }
        bucket = correct_examples if is_correct else incorrect_examples
        if len(bucket) < n_examples_to_save:
            bucket.append(entry)

    return {
        "n": len(records),
        "accuracy": n_correct / len(records),
        "accuracy_by_tier": {
            str(tier): {"accuracy": c / n, "n": n} for tier, (c, n) in sorted(tier_stats.items())
        },
        "correct_examples": correct_examples,
        "incorrect_examples": incorrect_examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="pretrained or finetuned checkpoint to evaluate")
    parser.add_argument("--config", required=True, help="model_l.json")
    parser.add_argument("--tokenizer", required=True, help="nepali_bpe.model")
    parser.add_argument("--data-dir", required=True, help="dir with test_a.jsonl/test_b.jsonl")
    parser.add_argument("--out", required=True, help="path to write the results JSON")
    parser.add_argument("--max-new-tokens", type=int, default=8, help="observed max answer length is 3 tokens")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
    )
    args = parser.parse_args()

    config = GPTConfig.from_json(args.config)
    model = GPTLanguageModel(config).to(args.device)
    payload = load_checkpoint(args.checkpoint, model, map_location=args.device)
    model.eval()

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)

    results = {"checkpoint": args.checkpoint, "checkpoint_step": payload["step"]}
    for split in ("test_a", "test_b"):
        split_path = os.path.join(args.data_dir, f"{split}.jsonl")
        results[split] = evaluate_split(model, sp, split_path, args.device, args.max_new_tokens)
        print(f"{split}: accuracy {results[split]['accuracy']:.4f} (n={results[split]['n']})")
        for tier, stats in results[split]["accuracy_by_tier"].items():
            print(f"  tier {tier}: {stats['accuracy']:.4f} (n={stats['n']})")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
