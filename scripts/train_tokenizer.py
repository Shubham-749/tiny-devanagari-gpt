"""Train a SentencePiece tokenizer from scratch for one language.

Generic wrapper (no language-specific logic), invoked once per language so
each model gets its own independent vocabulary -- run separately for
hindi/ and nepali/, never on combined data:

    python train_tokenizer.py --train-file ../hindi/data/processed/train.txt \
        --model-prefix ../hindi/tokenizer/hindi_bpe --vocab-size 32000

    python train_tokenizer.py --train-file ../nepali/data/processed/train.txt \
        --model-prefix ../nepali/tokenizer/nepali_bpe --vocab-size 32000

Produces `<model-prefix>.model` / `.vocab` (the trained tokenizer, loadable
via `sentencepiece.SentencePieceProcessor(model_file=...)`) plus a
`<model-prefix>_report.md` with vocab size, fertility, and UNK-rate
statistics measured on a held-out slice, and example tokenizations.
"""
import argparse
import json
from pathlib import Path

import sentencepiece as spm

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]  # <unk> is added automatically by SentencePiece


def train(train_file: Path, model_prefix: Path, vocab_size: int, model_type: str) -> None:
    """Train a SentencePiece model, writing `<model_prefix>.model` and `.vocab`."""
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=str(train_file),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=0.9995,  # near-total coverage of Devanagari + punctuation
        pad_id=0, bos_id=1, eos_id=2, unk_id=3,
        pad_piece="<pad>", bos_piece="<bos>", eos_piece="<eos>", unk_piece="<unk>",
        input_sentence_size=2_000_000,
        shuffle_input_sentence=True,
    )


def evaluate(model_path: Path, eval_file: Path, n_examples: int = 8) -> dict:
    """Measure fertility (tokens/word) and UNK rate on held-out text; collect example tokenizations."""
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    text = eval_file.read_text(encoding="utf-8")
    # eval_file is expected to be val.txt from build_corpus.py: docs separated by blank lines
    docs = [d.strip() for d in text.split("\n\n") if d.strip()]

    total_words, total_tokens, total_unk = 0, 0, 0
    examples = []
    for doc in docs:
        words = doc.split()
        ids = sp.encode(doc, out_type=int)
        total_words += len(words)
        total_tokens += len(ids)
        total_unk += sum(1 for i in ids if i == sp.unk_id())
        if len(examples) < n_examples and words:
            pieces = sp.encode(doc[:120], out_type=str)
            examples.append({"text": doc[:120], "pieces": pieces})

    return {
        "vocab_size": sp.vocab_size(),
        "eval_docs": len(docs),
        "eval_words": total_words,
        "eval_tokens": total_tokens,
        "fertility_tokens_per_word": total_tokens / total_words if total_words else 0.0,
        "avg_chars_per_token": sum(len(d) for d in docs) / total_tokens if total_tokens else 0.0,
        "unk_rate": total_unk / total_tokens if total_tokens else 0.0,
        "examples": examples,
    }


def write_report(report_path: Path, stats: dict, model_prefix: Path) -> None:
    """Write a Markdown report of tokenizer statistics for the Phase 1 report."""
    lines = [
        f"# Tokenizer report: {model_prefix.name}",
        "",
        f"- Vocabulary size: {stats['vocab_size']:,}",
        f"- Evaluated on: {stats['eval_docs']:,} held-out documents "
        f"({stats['eval_words']:,} words, {stats['eval_tokens']:,} tokens)",
        f"- Fertility (tokens/word): {stats['fertility_tokens_per_word']:.3f}",
        f"- Average characters/token: {stats['avg_chars_per_token']:.3f}",
        f"- UNK rate: {stats['unk_rate']:.4%}",
        "",
        "## Example tokenizations",
        "",
    ]
    for ex in stats["examples"]:
        lines.append(f"- `{ex['text']}`")
        lines.append(f"  -> {ex['pieces']}")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--eval-file", type=Path, default=None,
                         help="Defaults to train-file's sibling val.txt")
    parser.add_argument("--model-prefix", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--model-type", default="bpe", choices=["bpe", "unigram"])
    args = parser.parse_args()

    eval_file = args.eval_file or (args.train_file.parent / "val.txt")

    train(args.train_file, args.model_prefix, args.vocab_size, args.model_type)
    stats = evaluate(args.model_prefix.with_suffix(".model"), eval_file)
    write_report(args.model_prefix.parent / f"{args.model_prefix.name}_report.md", stats, args.model_prefix)

    print(json.dumps({k: v for k, v in stats.items() if k != "examples"}, indent=2, ensure_ascii=False))
    print(f"Model written to {args.model_prefix}.model / .vocab")
