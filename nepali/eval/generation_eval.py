"""Generation quality evaluation for Model L (Nepali): greedy + temperature
(0.5/1.0/1.5) continuations from held-out prefixes, scored against reference
continuations with BLEU-4/chrF/ROUGE-L, plus diversity diagnostics
(repetition rate, Distinct-1/2).

Usage:
    python nepali/eval/generation_eval.py \
        --checkpoint nepali/train/checkpoints/checkpoint_27999.pt \
        --config nepali/configs/model_l.json \
        --tokenizer nepali/tokenizer/nepali_bpe.model \
        --text-path nepali/data/processed/combined/test.txt \
        --out report/phase2/nepali/generation_eval.json
"""

import argparse
import json
import os
import sys

import sacrebleu
import sentencepiece as spm
import torch
from rouge_score import rouge_scorer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from transformer import GPTConfig, GPTLanguageModel  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from checkpoint import load_checkpoint  # noqa: E402

# (label, temperature, do_sample) -- greedy decoding is do_sample=False,
# temperature meaningless there; the three required temperatures all sample.
DECODING_SETTINGS = [
    ("greedy", 1.0, False),
    ("temp_0.5", 0.5, True),
    ("temp_1.0", 1.0, True),
    ("temp_1.5", 1.5, True),
]


def load_held_out_examples(
    text_path: str, sp: spm.SentencePieceProcessor, n_examples: int, prefix_tokens: int, continuation_tokens: int
) -> list:
    """Read lines (documents) from text_path and split each into a
    (prefix_ids, reference_text) pair: the first prefix_tokens tokens become
    the generation prompt, the next continuation_tokens become the reference
    to score generations against. Lines too short for both are skipped."""
    examples = []
    with open(text_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ids = sp.encode(line, out_type=int)
            if len(ids) < prefix_tokens + continuation_tokens:
                continue
            prefix_ids = ids[:prefix_tokens]
            reference_text = sp.decode(ids[prefix_tokens : prefix_tokens + continuation_tokens])
            examples.append((prefix_ids, reference_text))
            if len(examples) >= n_examples:
                break
    return examples


@torch.no_grad()
def generate_continuations(
    model: GPTLanguageModel,
    sp: spm.SentencePieceProcessor,
    examples: list,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
    device: str,
) -> list:
    """Generates for all examples in one batched call rather than looping one
    example at a time -- valid because load_held_out_examples always returns
    same-length prefixes (every one truncated to exactly prefix_tokens), so
    no padding/masking is needed to batch them. Looping individually here
    would mean e.g. 50 examples x 4 decoding settings = 200 separate
    autoregressive generate() calls instead of 4, which matters a lot on CPU.
    """
    prefix_len = len(examples[0][0])
    idx = torch.tensor([ex[0] for ex in examples], dtype=torch.long, device=device)  # (n_examples, prefix_len)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, do_sample=do_sample)
    return [sp.decode(out[i, prefix_len:].tolist()) for i in range(len(examples))]


class _SentencePieceTokenizerAdapter:
    """Adapts our SentencePieceProcessor to the tokenizer interface
    rouge_scorer.RougeScorer expects (an object with .tokenize(text) ->
    list[str]). rouge_score's own default tokenizer hardcodes a
    "[^a-z0-9]+" strip -- it silently turns any Devanagari text into an
    empty token list, which makes every ROUGE-L score exactly 0.0 regardless
    of actual overlap (confirmed directly: tokenize() on a Devanagari string
    returns []). Using our own tokenizer instead means ROUGE-L is computed
    over the same subword units the model actually operates on.
    """

    def __init__(self, sp: spm.SentencePieceProcessor):
        self.sp = sp

    def tokenize(self, text: str) -> list:
        return self.sp.encode(text, out_type=str)


def compute_generation_metrics(generations: list, references: list, sp: spm.SentencePieceProcessor) -> dict:
    """Corpus-level BLEU-4 and chrF (sacrebleu), plus example-averaged
    ROUGE-L F-measure (rouge_score has no built-in corpus aggregation, so we
    average per-example scores ourselves)."""
    bleu = sacrebleu.corpus_bleu(generations, [references])
    chrf = sacrebleu.corpus_chrf(generations, [references])

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False, tokenizer=_SentencePieceTokenizerAdapter(sp))
    rouge_l_scores = [scorer.score(ref, gen)["rougeL"].fmeasure for gen, ref in zip(generations, references)]
    rouge_l = sum(rouge_l_scores) / len(rouge_l_scores) if rouge_l_scores else 0.0

    return {"bleu4": bleu.score, "chrf": chrf.score, "rouge_l": rouge_l}


def compute_diversity(generations: list, sp: spm.SentencePieceProcessor) -> dict:
    """Fluency/diversity diagnostics over all generated text pooled together:
    Distinct-1/2 (unique unigram/bigram ratio) and a repetition rate (1 minus
    the fraction of 4-grams that are unique -- higher means more repeated
    phrasing, a common failure mode for small LMs)."""
    all_tokens = []
    for text in generations:
        all_tokens.extend(sp.encode(text, out_type=int))

    if not all_tokens:
        return {"distinct_1": 0.0, "distinct_2": 0.0, "repetition_rate": 0.0}

    distinct_1 = len(set(all_tokens)) / len(all_tokens)

    bigrams = list(zip(all_tokens, all_tokens[1:]))
    distinct_2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0

    fourgrams = [tuple(all_tokens[i : i + 4]) for i in range(len(all_tokens) - 3)]
    repetition_rate = 1 - (len(set(fourgrams)) / len(fourgrams)) if fourgrams else 0.0

    return {"distinct_1": distinct_1, "distinct_2": distinct_2, "repetition_rate": repetition_rate}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--text-path", required=True, help="held-out text (e.g. combined/test.txt)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-examples", type=int, default=50)
    parser.add_argument("--prefix-tokens", type=int, default=50)
    parser.add_argument("--continuation-tokens", type=int, default=50)
    parser.add_argument("--n-samples", type=int, default=5, help="qualitative examples to save in full")
    args = parser.parse_args()

    config = GPTConfig.from_json(args.config)
    model = GPTLanguageModel(config).to(args.device)
    load_checkpoint(args.checkpoint, model, map_location=args.device)
    model.eval()
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    print(f"loaded {args.checkpoint}")

    examples = load_held_out_examples(
        args.text_path, sp, args.n_examples, args.prefix_tokens, args.continuation_tokens
    )
    print(f"{len(examples)} held-out prefix/reference pairs loaded")
    references = [ref for _, ref in examples]

    results = {}
    for label, temperature, do_sample in DECODING_SETTINGS:
        generations = generate_continuations(
            model, sp, examples, args.continuation_tokens, temperature, do_sample, args.device
        )
        metrics = compute_generation_metrics(generations, references, sp)
        diversity = compute_diversity(generations, sp)

        qualitative = [
            {"prefix": sp.decode(examples[i][0]), "reference": references[i], "generated": generations[i]}
            for i in range(min(args.n_samples, len(examples)))
        ]

        results[label] = {**metrics, **diversity, "qualitative_samples": qualitative}
        print(
            f"{label}: BLEU-4 {metrics['bleu4']:.2f}, chrF {metrics['chrf']:.2f}, ROUGE-L {metrics['rouge_l']:.4f} | "
            f"distinct-1 {diversity['distinct_1']:.3f}, distinct-2 {diversity['distinct_2']:.3f}, "
            f"repetition {diversity['repetition_rate']:.3f}"
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
