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
Uploaded via `rclone`; raw data is a gzipped tar of the scraped `.txt`/manifest files, processed data
is the same `manual/` `public/` `combined/` layout described in [`report/phase1_report.md`](report/phase1_report.md).
Any single file over ~500MB was split before upload (Google's resumable-upload sessions kept expiring
on this connection for multi-GB single files) — each split-parts folder has a `REASSEMBLE.txt` with the
one-line `cat part_* > original_filename` command to reconstruct it.

- **Hindi raw/processed corpus**: https://drive.google.com/drive/folders/1bDix80cX3DjO8yYFQtrT3zvGHo7_Cv2N
  (`processed/public/train_parts/` holds `public/train.txt` split into 7 parts — reassemble per its `REASSEMBLE.txt`)
- **Nepali raw/processed corpus** — split across 4 folders (a parallel-upload race created duplicate
  same-named parent folders on Drive; rather than risk further data loss retrying Drive's move API,
  each is linked directly below):
  - Main processed data (top-level stats/splits + manual & public core files): https://drive.google.com/drive/folders/1tGY-ImQd2c98hRBu883tn1kPsdSlGxQf
  - `public/train.txt`, split into 9 parts: https://drive.google.com/drive/folders/1uqY_1kgjf5_AFP9wc5_2hsd52MKkmDMZ
  - `manual/train.txt`, split into 3 parts: https://drive.google.com/drive/folders/1bvD4SqPUZB_32KqFAniQ3Pgsh7xRdxOP
  - Raw scraped data (`nepali_raw.tar.gz`): https://drive.google.com/drive/folders/1W2RqN42Md7ZTwHwGr8bqWchuBV01VXxd
- **Model H pretrained checkpoints**: https://drive.google.com/drive/folders/1BdxKBuIBNkYs02j6Ec66imVLLFAaNiaS
  (`checkpoint_27999.pt`, final step of pretraining — val loss 3.3997, see [`report/phase2/hindi/`](report/phase2/hindi/) for full evaluation)
- **Model L pretrained checkpoints**: https://drive.google.com/drive/folders/1WMd7T1ijI9gALwpntxLPrinfySR58XRZ
  (`checkpoint_28000.pt`, final step of pretraining — val loss 3.5812, see [`report/phase2/nepali/`](report/phase2/nepali/) for full evaluation)
- **Model H finetuned checkpoints**: https://drive.google.com/drive/folders/1Z34MJ0Wum6xhC8sm5pJUImmtgtwxGYbU
  (`checkpoint_560.pt`, reasoning-finetuned from `checkpoint_27999.pt` — 73.4%/51.6% test_a/test_b accuracy, see [`report/phase3/hindi/`](report/phase3/hindi/) for full evaluation)
- **Model L finetuned checkpoints**: https://drive.google.com/drive/folders/1Y-6oDpwj_zEuuiE2IAEPpcIeMtJFJgIt
  (`checkpoint_560.pt`, reasoning-finetuned from `checkpoint_28000.pt` — 60.8%/50.9% test_a/test_b accuracy, see [`report/phase3/nepali/`](report/phase3/nepali/) for full evaluation)

## Reproduction steps

Phase 1 (data collection, cleaning, splits, tokenizers): see [`report/phase1_report.md`](report/phase1_report.md) §8
for the full command sequence, or run the manual scrapers under `hindi/data/raw/` / `nepali/data/raw/`,
then `scripts/process_fineweb_parquet.py`, `scripts/build_corpus.py`, and `scripts/train_tokenizer.py` in that order.

Phase 2 (model implementation, pretraining, evaluation): see [`report/phase2_report.md`](report/phase2_report.md) §9
for the full command sequence.

Phase 3 (reasoning data generation, finetuning, accuracy eval, attention comparison): see
[`report/phase3_report.md`](report/phase3_report.md) §9 for the full command sequence.

Bonus ablation (no positional embeddings, Model H only): see [`report/bonus_report.md`](report/bonus_report.md) §4
for the full command sequence.

## Phase status

- [x] Phase 1 — Data collection & tokenizer construction (due 19 Aug 2026) — see [`report/phase1_report.md`](report/phase1_report.md)
- [x] Phase 2 — Model implementation, pretraining, evaluation (due 5 Sep 2026, extended to 7 Sep 2026) — see [`report/phase2_report.md`](report/phase2_report.md)
- [x] Phase 3 — Reasoning finetuning, attention analysis, final report (due 16 Sep 2026) — see [`report/phase3_report.md`](report/phase3_report.md)
- [x] Bonus (optional) — No-positional-embeddings ablation on Model H — see [`report/bonus_report.md`](report/bonus_report.md)
