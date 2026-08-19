[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/Q6gOCxoh)

# Monolingual Transformer LMs — Hindi & Nepali

Individual project for *Language Models and Agents* (Monsoon 2026): two independent decoder-only
Transformer language models trained from scratch, entirely in PyTorch (no pretrained models, no
pretrained tokenizers, no `nn.Transformer*` / HuggingFace model classes).

| | Model H | Model L |
|---|---|---|
| Language | Hindi | Nepali |
| Tier | Higher-resource | Lower-resource (allowed list) |
| Script | Devanagari | Devanagari |
| Params | ~25M | ~25M |
| Pretraining tokens (actual, tokenizer-measured) | 490.3M (21.81% manual) | 545.3M (21.69% manual) |

Model H and Model L do not share data, tokenizer, vocabulary, or weights.

## Repository layout

```
hindi/            # Model H — self-contained
  data/raw/        # (gitignored) downloaded + manually collected raw text
  data/processed/  # (gitignored) cleaned corpus, splits, stats
  tokenizer/       # tokenizer training code + trained vocab/model files
  model/           # transformer architecture
  train/           # pretraining / finetuning scripts
  eval/            # evaluation + attention analysis scripts
  configs/         # hyperparameter / training configs
nepali/            # Model L — same structure as hindi/
report/            # per-phase reports (plots, tables, heatmaps, written analysis)
scripts/           # shared utilities (if truly shared, non-model-specific)
```

## Google Drive links (large artifacts)

Datasets, tokenized corpora, and model checkpoints are hosted on Google Drive (not committed to git).

- Hindi raw/processed corpus: _TBD_
- Nepali raw/processed corpus: _TBD_
- Model H pretrained checkpoints: _TBD_
- Model L pretrained checkpoints: _TBD_
- Model H finetuned checkpoints: _TBD_
- Model L finetuned checkpoints: _TBD_

## Reproduction steps

Phase 1 (data collection, cleaning, splits, tokenizers): see [`report/phase1_report.md`](report/phase1_report.md) §8
for the full command sequence, or run the manual scrapers under `hindi/data/raw/` / `nepali/data/raw/`,
then `scripts/process_fineweb_parquet.py`, `scripts/build_corpus.py`, and `scripts/train_tokenizer.py` in that order.

Phase 2/3 steps will be added here as those phases land.

## Phase status

- [x] Phase 1 — Data collection & tokenizer construction (due 19 Aug 2026) — see [`report/phase1_report.md`](report/phase1_report.md)
- [ ] Phase 2 — Model implementation, pretraining, evaluation (due 5 Sep 2026)
- [ ] Phase 3 — Reasoning finetuning, attention analysis, final report (due 16 Sep 2026)
