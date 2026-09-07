# Phase 2 Report — Model Implementation, Pretraining, and Evaluation

**Models:** Model H = Hindi (higher-resource), Model L = Nepali (lower-resource). Both are decoder-only
Transformer language models implemented from scratch in PyTorch (no `nn.Transformer*`, no HuggingFace
model classes, no pretrained weights) and pretrained independently — no shared data, tokenizer,
vocabulary, or weights between the two.

---

## 1. Deliverables map

| # | Required deliverable | Location |
|---|---|---|
| 1 | Transformer architecture implementation | `hindi/model/transformer.py`, `nepali/model/transformer.py` |
| 2 | Pretraining script (from scratch, checkpoint-resume) | `hindi/train/train.py`, `nepali/train/train.py`, `*/train/checkpoint.py` |
| 3 | Pretrained checkpoints (one per language) | Google Drive — too large for git. Model H: https://drive.google.com/drive/folders/1BdxKBuIBNkYs02j6Ec66imVLLFAaNiaS (`checkpoint_27999.pt`). Model L: https://drive.google.com/drive/folders/1WMd7T1ijI9gALwpntxLPrinfySR58XRZ (`checkpoint_28000.pt`). Also linked from [`README.md`](../README.md#google-drive-links-large-artifacts) |
| 4 | Intrinsic evaluation (perplexity, bits-per-byte) | `hindi/eval/intrinsic_metrics.py`, `nepali/eval/intrinsic_metrics.py` → `report/phase2/{hindi,nepali}/intrinsic_metrics.json` |
| 5 | Generation quality evaluation (BLEU/chrF/ROUGE-L + diversity) | `hindi/eval/generation_eval.py`, `nepali/eval/generation_eval.py` → `report/phase2/{hindi,nepali}/generation_eval.json` |
| 6 | Attention analysis (heatmaps, entropy, mean attention distance) | `hindi/eval/attention_analysis.py`, `nepali/eval/attention_analysis.py` → `report/phase2/{hindi,nepali}/attention/` |
| 7 | Training logs / loss curves | `hindi/eval/plot_loss_curve.py`, `nepali/eval/plot_loss_curve.py` → `report/phase2/{hindi,nepali}/loss_curve.png` |

Checkpoints are gitignored (large binaries) and uploaded to Google Drive instead, per the assignment's
"do not commit large binary artifacts to git" rule — same convention as Phase 1's raw/processed corpora.

---

## 2. Model architecture

Both models share the identical architecture and hyperparameters (only the tokenizer/vocabulary differ),
defined in `hindi/model/transformer.py` / `nepali/model/transformer.py`:

- **Type:** decoder-only, pre-norm Transformer (GPT-style), built from PyTorch primitives only.
- **Attention:** multi-head causal self-attention with a combined QKV projection, explicit
  `(B, T, d_model) → (B, n_head, T, d_k)` reshape, scaled dot-product attention with an additive causal
  mask (`-inf` via a registered `torch.triu` buffer, not a library-provided causal-attention call), and
  an output projection.
- **Feed-forward:** two-layer MLP with GELU, `d_ff = 4 × d_model`.
- **Positional encoding:** learned absolute positional embeddings (not RoPE/ALiBi).
- **Weight tying:** input token embedding and output projection share weights.

| Hyperparameter | Value |
|---|---|
| `vocab_size` | 10,000 (per-language, from Phase 1's tokenizers) |
| `context_length` | 256 |
| `d_model` | 512 |
| `n_layer` | 8 |
| `n_head` | 8 (`d_k` = 64) |
| `d_ff` | 2048 |
| `dropout` | 0.1 |
| **Total parameters** | **25,351,168** (identical for both models — vocab size and all dims match) |

---

## 3. Training setup

- **Optimizer:** AdamW, peak LR `3e-4`, weight decay `0.1`, gradient clipping at norm `1.0`.
- **Schedule:** linear warmup over 1,000 steps, then cosine decay to `0.1 ×` peak LR (min LR `3e-5`) at
  the configured `--max-steps`.
- **Batching:** batch size 64, context length 256 → 16,384 tokens/step, sampled as random
  non-overlapping-within-batch windows from the tokenized `train.bin` (`TokenWindowDataset.get_batch`).
- **Checkpointing:** full state (weights + optimizer + scheduler + step + config) saved every 500 steps,
  atomic write, keeping the last 3 — required for resuming across Kaggle's session-length limits (see §7).
- **Compute:** Kaggle Notebooks, T4×2 GPU, ~30 GPU-hours/week quota.

### 3.1 Stopping criterion

Neither model trained to the originally-planned 35,000 steps. Both were stopped early based on a
**diminishing-returns analysis**: the (random-sampled, so noisy) validation loss logged during training
was tracked in ~2,000-step windows, and each model was stopped once its per-1,000-step improvement rate
had clearly flattened relative to earlier in training, rather than at an arbitrary fixed step count.

| | Model H (Hindi) | Model L (Nepali) |
|---|---|---|
| Stopped at step | 27,999 | 28,000 |
| Early-training improvement rate | ~0.48 loss/1000 steps | ~0.20+ loss/1000 steps |
| Late-training improvement rate | ~0.027 loss/1000 steps | ~0.005–0.02 loss/1000 steps |
| Tokens seen during training (steps × 16,384, with replacement) | ~458.7M | ~458.7M |
| Total corpus tokens (Phase 1, tokenizer-measured) | 490.3M | 545.3M |

Both models were stopped at essentially the same step count by design, once flattening was confirmed —
giving comparable training compute per model despite Nepali's slightly larger corpus, and (because
`--max-steps` was recomputed to match each actual stop point) letting the cosine schedule genuinely
anneal to its floor in the final steps rather than being cut off mid-decay.

Token exposure at the stop point is under one full pass over each corpus (~0.94× for Hindi, ~0.84× for
Nepali) — consistent with a ~25M-parameter model on a ~500M-token corpus under a real GPU-hour budget,
not a sign of under-training relative to the loss-flattening evidence above.

---

## 4. Pretraining loss curves

![Hindi loss curve](phase2/hindi/loss_curve.png)
![Nepali loss curve](phase2/nepali/loss_curve.png)

Both curves are reconstructed from the per-checkpoint `step | train loss | val loss` lines printed
throughout training (train loss sampled every 500 steps, val loss likewise) rather than from
`train_log.csv` directly — see §7 for why. Both show the expected shape: steep initial descent, then a
long, progressively flattening tail, consistent with the stopping-criterion analysis in §3.1.

---

## 5. Intrinsic metrics

Computed by `intrinsic_metrics.py`, which **exhaustively** walks every non-overlapping
`context_length`-token window of the held-out split exactly once (unlike training's random-sampled val
loss), giving a reproducible statistic. Bits-per-byte (BPB) divides total negative log-likelihood (in
bits) by the held-out text's raw UTF-8 byte count rather than token count, making it the fair
cross-model comparison despite the two tokenizers having different fertility (Nepali: 1.592
tokens/word vs Hindi: 1.385, per Phase 1 §6).

| | Model H (Hindi) — val | Model H (Hindi) — test | Model L (Nepali) — val | Model L (Nepali) — test |
|---|---|---|---|---|
| Cross-entropy (nats/token) | 3.4045 | 3.4160 | 3.5812 | 3.5900 |
| Perplexity | 30.10 | 30.45 | 35.91 | 36.23 |
| **Bits-per-byte** | **0.5325** | **0.5350** | **0.4559** | **0.4571** |

Hindi has lower perplexity (a token-count-normalized metric, favoring the tokenizer with lower
fertility), but Nepali has the **lower** bits-per-byte — the fairer comparison once tokenizer fertility
is normalized out. Read together: Nepali's model compresses its held-out text about as well as Hindi's
does per byte of actual text, despite being the lower-resource language with a smaller corpus (545.3M vs
490.3M tokens is not the relevant comparison here — token *fertility* and script complexity matter more
than raw corpus size at this scale) — a reasonable outcome given both models saw comparable training
compute (§3.1) and neither completed a full epoch.

---

## 6. Generation quality

`generation_eval.py` generates continuations for 50 held-out prefixes (50 tokens in, 50 tokens out) under
four decoding settings — greedy, and temperature 0.5/1.0/1.5 sampling — and scores each against the true
continuation with corpus-level BLEU-4 and chrF (sacrebleu), and example-averaged ROUGE-L F-measure. ROUGE-L
uses a custom SentencePiece-based tokenizer adapter rather than `rouge_score`'s default (which hardcodes an
`[^a-z0-9]+` strip and silently scores all-Devanagari text 0.0 — see §7). Diversity diagnostics
(Distinct-1/2, 4-gram repetition rate) are computed over all pooled generations per setting.

### 6.1 Model H (Hindi)

| Decoding | BLEU-4 | chrF | ROUGE-L | Distinct-1 | Distinct-2 | Repetition rate |
|---|---|---|---|---|---|---|
| Greedy | 0.28 | 11.75 | 0.1023 | 0.114 | 0.232 | 0.662 |
| Temp 0.5 | 0.45 | 14.29 | 0.1201 | 0.231 | 0.531 | 0.262 |
| Temp 1.0 | 0.37 | 16.10 | 0.0959 | 0.456 | 0.921 | 0.002 |
| Temp 1.5 | 0.07 | 15.61 | 0.0527 | 0.670 | 0.994 | 0.000 |

### 6.2 Model L (Nepali)

| Decoding | BLEU-4 | chrF | ROUGE-L | Distinct-1 | Distinct-2 | Repetition rate |
|---|---|---|---|---|---|---|
| Greedy | 1.54 | 18.49 | 0.1218 | 0.194 | 0.341 | 0.545 |
| Temp 0.5 | 1.75 | 21.72 | 0.1361 | 0.330 | 0.604 | 0.214 |
| Temp 1.0 | 0.47 | 21.25 | 0.0971 | 0.565 | 0.931 | 0.006 |
| Temp 1.5 | 0.06 | 18.84 | 0.0401 | 0.727 | 0.989 | 0.000 |

### 6.3 Discussion

The same pattern holds for both models: **greedy and low-temperature decoding score highest on
n-gram-overlap metrics (BLEU-4/chrF/ROUGE-L) but collapse into visible repetition** (repetition rate
0.55–0.66 at greedy — qualitative samples show literal phrase loops, e.g. Hindi's greedy sample repeating
"१ करोड़" dozens of times). **Temperature 1.0+ fixes the repetition (rate → ~0) and diversity climbs
sharply (Distinct-2 > 0.9), but overlap-based scores drop**, because sampling diverges from the one
reference continuation even when the output stays plausible-looking. Temperature 0.5 is the practical
sweet spot for both languages — it gets the best or near-best BLEU-4/chrF/ROUGE-L *and* keeps repetition
markedly lower than greedy. Nepali scores consistently higher than Hindi on the overlap metrics at every
decoding setting — likely reflecting Nepali's held-out news-domain text being more formulaic/templated
(gold/currency-rate articles, as seen in the qualitative samples) than Hindi's more varied
historical/biographical held-out text, rather than Nepali's model being intrinsically better (its BPB
in §5 is actually slightly better, but not by a margin that alone explains this gap).

Qualitative samples for both models (prefix / reference / generated) are preserved in full in the
respective `generation_eval.json` files.

---

## 7. Attention analysis

`attention_analysis.py` produces, per model: (a) full per-layer/per-head heatmaps for 3 real held-out
sentences at the earliest and latest layer (48 PNGs total per model — 3 examples × 2 layers × 8 heads,
in `report/phase2/{hindi,nepali}/attention/`), and (b) attention entropy and mean attention distance for
*every* layer/head, averaged over 100 held-out windows (not just the 2 layers plotted).

### 7.1 Per-layer averages

| Layer | Hindi entropy (nats) | Hindi mean attn. distance | Nepali entropy (nats) | Nepali mean attn. distance |
|---|---|---|---|---|
| 0 | 3.97 | 45.5 | 3.99 | 43.1 |
| 1 | 3.59 | 41.4 | 3.81 | 43.4 |
| 2 | 2.68 | 30.3 | 3.17 | 47.9 |
| 3 | 2.52 | 21.1 | 2.13 | 9.9 |
| 4 | 1.98 | 10.1 | 2.20 | 9.4 |
| 5 | 2.15 | 16.7 | 1.95 | 11.4 |
| 6 | 2.58 | 51.0 | 2.54 | 40.2 |
| 7 | 3.07 | 44.0 | 3.25 | 46.9 |

### 7.2 Discussion

Both models show the same qualitative shape across depth: **early layers (0–1) attend broadly** (high
entropy, long mean attention distance — consistent with building general context), **middle layers
(3–5) sharpen into more local, lower-entropy attention** (both models' minimum entropy and shortest mean
distance land in this range — Hindi at layer 4, Nepali at layer 4 also), and **late layers (6–7) widen
back out** to longer-range, higher-entropy attention, plausibly integrating local features back into a
broader context ahead of the output projection. This "broad → narrow → broad" depth pattern is
consistent between the two independently-trained models despite no shared weights or data, suggesting
it's a property of the architecture/training objective rather than a corpus-specific artifact.
Individual heads still vary substantially within a layer (e.g. Hindi layer 0 ranges from entropy 3.31 to
4.39 across its 8 heads), indicating some head specialization even within a shared layer-level trend —
visible directly in the per-head heatmap PNGs.

---

## 8. Known limitations / notes for the grader

- **Training-log gaps, and how they were closed.** `train_log.csv` (written by `train/train.py`'s
  `CsvLogger`) is regenerated fresh in each Kaggle session's freshly-cloned repo — unlike checkpoints and
  tokenized data, it was never explicitly copied forward across session restarts, so the CSV surviving in
  any single saved Kaggle output only ever covered that session's final continuous stretch (Hindi:
  steps 21000–28000 out of 27999 total; Nepali: steps 16500–28000 out of 28000 total). Both `loss_curve.png`
  files in this report are instead reconstructed from the `step | train loss | val loss` lines printed to
  each session's cell output throughout the whole project — recovered from this session's own chat history
  plus, for the remaining gaps, each Kaggle notebook's version history (older saved versions' cell
  outputs). This closed Nepali's curve to a fully continuous 0→28000 and Hindi's to a fully continuous
  100→27999, with no interpolated/invented segments in the final versions.
- **The "data must be local" Kaggle bug.** Early in Phase 2, checkpoints and eval scripts were pointed
  directly at the read-only `/kaggle/input/...` mount. Kaggle's Quick Save only persists
  `/kaggle/working/`, so anything read from the input mount but never copied into a writable local path
  was silently absent from the next session's saved output — this caused a real loss of Hindi's early
  training progress and Nepali's first tokenized dataset before being root-caused and fixed. Every
  training/eval command in both languages now explicitly copies data and checkpoints into
  `/kaggle/working/` at the start of each session.
- **ROUGE-L tokenizer.** `rouge_score`'s default tokenizer hardcodes an `[^a-z0-9]+` strip, which silently
  reduces any Devanagari text to an empty token list and scores every example 0.0 regardless of actual
  overlap. Fixed with a custom tokenizer adapter (`_SentencePieceTokenizerAdapter` in
  `generation_eval.py`) that tokenizes with the model's own SentencePiece model instead.
- **`intrinsic_metrics.json`'s val loss vs. the README's reported val loss.** The README's per-checkpoint
  val loss figure (e.g. "3.3997" for Hindi) is training's random-sampled val loss at the final logged
  step — a quick, noisy training-time diagnostic. `intrinsic_metrics.json`'s val figure (§5) is the
  exhaustive, reproducible evaluation-time statistic over the *entire* val split, and is the one that
  should be treated as authoritative for cross-model comparison.
- Both models' pretrained checkpoints are the single final step reached (Hindi: `checkpoint_27999.pt`,
  Nepali: `checkpoint_28000.pt`) — intermediate checkpoints were pruned to the last 3 during training
  (disk-space management) and are not separately preserved.

---

## 9. Reproduction steps

```bash
# Pretraining (from the tokenized bin/ produced in Phase 1)
python hindi/train/train.py \
    --data-dir hindi/data/processed/bin --config hindi/configs/model_h.json \
    --ckpt-dir hindi/train/checkpoints --device cuda \
    --max-steps 28000 --eval-interval 500 --ckpt-interval 500

# Intrinsic metrics
python hindi/eval/intrinsic_metrics.py \
    --checkpoint hindi/train/checkpoints/checkpoint_27999.pt --config hindi/configs/model_h.json \
    --split-dir hindi/data/processed/bin --text-dir hindi/data/processed/combined \
    --out report/phase2/hindi/intrinsic_metrics.json

# Generation quality
python hindi/eval/generation_eval.py \
    --checkpoint hindi/train/checkpoints/checkpoint_27999.pt --config hindi/configs/model_h.json \
    --tokenizer hindi/tokenizer/hindi_bpe.model --text-path hindi/data/processed/combined/test.txt \
    --out report/phase2/hindi/generation_eval.json

# Attention analysis
python hindi/eval/attention_analysis.py \
    --checkpoint hindi/train/checkpoints/checkpoint_27999.pt --config hindi/configs/model_h.json \
    --tokenizer hindi/tokenizer/hindi_bpe.model --text-path hindi/data/processed/combined/test.txt \
    --bin-path hindi/data/processed/bin/test.bin --out-dir report/phase2/hindi/attention

# Loss curve
python hindi/eval/plot_loss_curve.py \
    --log-path hindi/train/logs/train_log.csv --out report/phase2/hindi/loss_curve.png
```

(Nepali follows the identical sequence with `nepali/` paths and `checkpoint_28000.pt`.)

**Pretrained checkpoint links (Google Drive):**
- Model H (Hindi), `checkpoint_27999.pt`: https://drive.google.com/drive/folders/1BdxKBuIBNkYs02j6Ec66imVLLFAaNiaS
- Model L (Nepali), `checkpoint_28000.pt`: https://drive.google.com/drive/folders/1WMd7T1ijI9gALwpntxLPrinfySR58XRZ

(Also linked from the top-level [`README.md`](../README.md#google-drive-links-large-artifacts), alongside
the raw/processed corpora and tokenizer links from Phase 1.)
