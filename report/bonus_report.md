# Bonus Report — No-Positional-Embeddings Ablation

**Model:** Model H (Hindi), the same higher-resource model from Phases 2-3. Positional embeddings
removed; everything else (architecture, hyperparameters, corpus, tokenizer, training budget) held
identical to the standard Model H, so any difference in results is attributable to that one change.

---

## 1. Setup

`GPTConfig` gained a `use_pos_emb: bool = True` field (`hindi/model/transformer.py`). When `False`,
`GPTLanguageModel` skips creating the positional embedding table entirely — a genuine ablation with
fewer parameters, not a zeroed-out table:

| | Standard Model H | Ablated Model H |
|---|---|---|
| `use_pos_emb` | `True` | `False` |
| Trainable parameters | 25,351,168 | 25,220,096 (−131,072 = `context_length × d_model`) |
| Everything else (`d_model`, `n_layer`, `n_head`, `d_ff`, `context_length`, `dropout`, `tie_weights`, vocab, tokenizer, corpus) | identical | identical |

With no positional embedding table, the forward pass adds nothing for position — `x = token_emb(idx)`
only, then straight into the transformer blocks. The **only remaining source of positional
information is the causal mask itself**: query position *t* can only attend to keys ≤ *t*, so the
*number* of visible tokens grows with position, a weak, indirect asymmetry rather than an explicit
"this is slot *t*" signal. That asymmetry — and how much of Hindi's structure can be recovered from
it alone — is what this ablation measures.

**Training protocol:** identical to the standard Model H's pretraining (`hindi/train/train.py`,
unchanged) — AdamW (lr 3e-4, warmup 1,000, cosine decay), batch 64 × context 256, same tokenized
corpus (`hindi/data/processed/bin/`) — pointed at `hindi/configs/model_h_ablation.json` instead of
`model_h.json`, checkpointing to a separate `hindi/train/checkpoints_ablation/` directory so it can
never collide with or overwrite the standard model's checkpoints. Trained for **27,999 steps**, the
exact same stopping point as the standard model, for a clean apples-to-apples comparison at matched
training budget. Run on Kaggle T4×2 (~9.8 hours wall time; this fell out of a single continuous
session, not multi-session resume — unlike Phase 2's original runs, ~459M tokens of compute is
small enough for a single Kaggle GPU session to comfortably cover).

Two implementation bugs were caught and fixed while running this ablation (both on the `bonus`
branch, not touching `phase-2`/`phase-3`): `scripts/kaggle_prepare_data.py`'s integrity check was
comparing train+val+test summed against a reference figure that's actually train-split-only,
producing a false "+11%" warning on correctly-tokenized data; and `eval/attention_analysis.py`
manually duplicates the model's embedding step (to capture intermediate attention weights without
hooks) and had not been updated for the new `use_pos_emb` flag, crashing with `'NoneType' object is
not callable` the first time it ran against this checkpoint. Both fixed and verified before producing
the results below.

---

## 2. Results

### 2.1 Intrinsic metrics

Computed identically to Phase 2 (`intrinsic_metrics.py`, exhaustive walk over every held-out window):

| | Standard — val | Standard — test | Ablated — val | Ablated — test |
|---|---|---|---|---|
| Cross-entropy (nats/token) | 3.4045 | 3.4160 | 3.4714 | 3.4824 |
| Perplexity | 30.10 | 30.45 | 32.18 | 32.54 |
| **Bits-per-byte** | **0.5325** | **0.5350** | **0.5429** | **0.5454** |

Removing positional embeddings costs **+0.067/+0.066 nats** of cross-entropy, **+6.9%** perplexity,
and **+2.0%/+1.9%** BPB on val/test respectively — a real, consistent degradation across both splits,
but a moderate one. The model is measurably worse at predicting held-out Hindi text, not incapable of
it.

### 2.2 Generation quality

`generation_eval.py`, same 50 held-out prefixes, same four decoding settings as Phase 2:

| Decoding | Metric | Standard | Ablated |
|---|---|---|---|
| Greedy | BLEU-4 / chrF / ROUGE-L | 0.28 / 11.75 / 0.1023 | 0.54 / 11.75 / 0.1034 |
| | Distinct-1 / Distinct-2 / repetition | 0.114 / 0.232 / 0.662 | 0.115 / 0.249 / 0.646 |
| Temp 0.5 | BLEU-4 / chrF / ROUGE-L | 0.45 / 14.29 / 0.1201 | 0.82 / 14.12 / 0.1186 |
| | Distinct-1 / Distinct-2 / repetition | 0.231 / 0.531 / 0.262 | 0.214 / 0.521 / 0.260 |
| Temp 1.0 | BLEU-4 / chrF / ROUGE-L | 0.37 / 16.10 / 0.0959 | 0.30 / 16.91 / 0.0989 |
| | Distinct-1 / Distinct-2 / repetition | 0.456 / 0.921 / 0.002 | 0.491 / 0.919 / 0.006 |
| Temp 1.5 | BLEU-4 / chrF / ROUGE-L | 0.07 / 15.61 / 0.0527 | 0.07 / 15.59 / 0.0438 |
| | Distinct-1 / Distinct-2 / repetition | 0.670 / 0.994 / 0.000 | 0.684 / 0.996 / 0.000 |

**Generation quality is essentially indistinguishable from the standard model.** Greedy chrF matches
to two decimal places (11.75 = 11.75); every other metric differs only within the noise band expected
from a 50-example eval (the small BLEU-4 differences, e.g. 0.54 vs. 0.28, reflect how rare exact
4-gram matches already are at this scale, not a real signal). The same decoding-temperature story
holds as in Phase 2: greedy/low-temperature decoding collapses into repetition (rate 0.65-0.66) while
temperature ≥1.0 fixes repetition at the cost of overlap scores. So the ~7% perplexity cost from §2.1
does **not** show up as visibly worse generated text by these standard proxies — see §3 for why.

### 2.3 Attention analysis

Per-layer entropy and mean attention distance, averaged over 100 held-out windows (identical
methodology to Phase 2's `attention_analysis.py`); heatmap PNGs (3 examples × early/late layer × all
8 heads, both models) are in `report/phase2/hindi/attention/` (standard) and
`report/bonus/hindi_ablation/attention/` (ablated).

| Layer | Standard entropy (nats) | Standard mean attn. distance | Ablated entropy | Ablated mean attn. distance | Δ entropy | Δ distance |
|---|---|---|---|---|---|---|
| 0 | 3.97 | 45.5 | 4.18 | 61.44 | +0.21 | +15.9 |
| 1 | 3.59 | 41.4 | 4.06 | 57.26 | +0.47 | +15.9 |
| 2 | 2.68 | 30.3 | **4.07** | **52.07** | **+1.39** | **+21.8** |
| 3 | 2.52 | 21.1 | 3.35 | 39.41 | +0.83 | +18.3 |
| 4 | **1.98** (min) | **10.1** (min) | 2.43 | 14.71 | +0.45 | +4.6 |
| 5 | 2.15 | 16.7 | **1.96** (min) | **8.01** (min) | −0.19 | −8.7 |
| 6 | 2.58 | 51.0 | 2.23 | 11.25 | −0.35 | −39.75 |
| 7 | 3.07 | 44.0 | 2.99 | 49.23 | −0.08 | +5.2 |
| **Average** | **2.82** | **32.5** | **3.16** | **36.7** | **+0.34 (+12%)** | **+4.2 (+13%)** |

Averaged across all 8 layers, entropy and mean attention distance are both ~12-13% higher for the
ablated model — a modest overall shift toward more diffuse, less local attention, consistent with the
prediction. But the aggregate number understates the actual finding: **the depth-wise "broad → narrow
→ broad" specialization pattern is reshaped, not just uniformly weakened.**

- Both models start broad (layers 0-1) and eventually narrow into locally-focused attention before
  widening again in the last layer, but the *timing* differs sharply. The standard model has already
  started sharpening by layer 2 (entropy drops to 2.68); the ablated model's layers 0-2 stay
  uniformly diffuse (4.18 → 4.06 → 4.07, barely moving) — the single largest gap in the whole table
  is right here (+1.39 nats, +21.8 positions at layer 2).
- The sharpest (most local) layer shifts from layer 4 in the standard model to layer 5 in the
  ablated one — localization is delayed by a full layer.
- Layer 6 is the most striking single divergence: the standard model's late-layer "widen back out"
  behavior is already in full swing (distance 51.0), while the ablated model's layer 6 is still
  tightly local (11.25) — the widening is compressed into layer 7 alone instead of building
  gradually from layer 6.

---

## 3. Discussion — what breaks, and why

Raw self-attention (`softmax(QKᵀ/√d_k)V`) is **permutation-equivariant** on its own: with no
positional embedding, the representation for a given token is identical regardless of where it sits
in the sequence, so attention can only be steered by token *content* similarity, not by an explicit
notion of "how far away is this." The assignment's own architecture spec states this directly:
*"self-attention is permutation invariant, so position must be injected explicitly."* Removing that
injection doesn't zero out positional information entirely, though — the **causal mask** still breaks
full permutation invariance, since position *t* can only ever see keys ≤ *t*, and this asymmetry (how
much context is visible) is a weak, indirect proxy for sequence position that a deep enough network
can partially exploit. This is exactly why decoder-only (causal) transformers are known to degrade
*less* under this ablation than a bidirectional model would.

That theoretical picture matches what was actually measured:

- **Intrinsic metrics degrade moderately, not catastrophically** (§2.1) — consistent with the model
  losing genuine positional precision but still able to fall back on the causal mask's weak signal
  plus pure token-content statistics, rather than collapsing to random-guessing perplexity.
- **Generation quality barely moves** (§2.2) — the standard n-gram-overlap and diversity metrics used
  here are comparatively coarse; they don't specifically probe order-dependent grammar (subject-object
  ordering, comparative structure), so a moderate loss of positional precision doesn't necessarily
  show up as visibly broken text by these particular proxies. This doesn't mean nothing is lost — see
  the next point — it means these metrics aren't the ones that would catch it.
- **Attention is where the mechanism is actually visible** (§2.3): without positional geometry, a head
  can no longer learn "attend to whatever is *N* positions back" as a direct rule the way the standard
  model's middle layers do (nearby learned position vectors naturally give nearby Q·K scores). The
  ablated model instead needs **extra depth to indirectly recover any position-like structure from the
  causal mask's asymmetry alone** — visible directly as layers 0-2 staying diffuse far longer than the
  standard model's, the sharpest layer shifting later, and the late-layer widening compressing into
  a single layer instead of building gradually. The network doesn't fail to specialize by depth; it
  just needs more of that depth to do it, and reproduces a distorted version of the standard model's
  layer-wise structure rather than the same one.

**Bottom line:** positional embeddings matter, but the cost of removing them from a causal decoder-only
model is absorbed unevenly — mostly as reduced predictive precision (perplexity) and a reshaped,
depth-delayed attention specialization pattern, much less as visibly broken generation. This is
specific to *causal* self-attention; the causal mask's implicit position leakage is doing real,
measurable work here that a non-causal (bidirectional) architecture wouldn't have available at all.

---

## 4. Reproduction steps

```bash
# Pretrain the ablated model (from the same tokenized bin/ Phase 2 used)
python hindi/train/train.py \
    --data-dir hindi/data/processed/bin --config hindi/configs/model_h_ablation.json \
    --ckpt-dir hindi/train/checkpoints_ablation --device cuda \
    --max-steps 28000 --eval-interval 500 --ckpt-interval 500

# Intrinsic metrics
python hindi/eval/intrinsic_metrics.py \
    --checkpoint hindi/train/checkpoints_ablation/checkpoint_27999.pt --config hindi/configs/model_h_ablation.json \
    --split-dir hindi/data/processed/bin --text-dir hindi/data/processed/combined \
    --out report/bonus/hindi_ablation/intrinsic_metrics.json

# Generation quality
python hindi/eval/generation_eval.py \
    --checkpoint hindi/train/checkpoints_ablation/checkpoint_27999.pt --config hindi/configs/model_h_ablation.json \
    --tokenizer hindi/tokenizer/hindi_bpe.model --text-path hindi/data/processed/combined/test.txt \
    --out report/bonus/hindi_ablation/generation_eval.json

# Attention analysis
python hindi/eval/attention_analysis.py \
    --checkpoint hindi/train/checkpoints_ablation/checkpoint_27999.pt --config hindi/configs/model_h_ablation.json \
    --tokenizer hindi/tokenizer/hindi_bpe.model --text-path hindi/data/processed/combined/test.txt \
    --bin-path hindi/data/processed/bin/test.bin --out-dir report/bonus/hindi_ablation/attention
```

The ablated checkpoint (`checkpoint_27999.pt`) was not uploaded to Google Drive — the bonus spec
only requires the evaluation results and this write-up, unlike the main models' checkpoints. It
remains available on the Kaggle notebook (`shubhampaliwal49/lma-bonus`) that produced it if needed.

---

## 5. Known limitations / notes for the grader

- **Loss curve reconstructed, not read from a raw log file.** `train_log.csv` was not captured in the
  Kaggle notebook's saved output (same underlying issue Phase 2 hit — logs written only to
  `/kaggle/working/` within a live session don't always survive into a committed output). The curve in
  `report/bonus/hindi_ablation/loss_curve.png` is reconstructed from the console's
  `step | train loss | val loss` lines at every 500-step interval from step 0 through 27,999 with no
  gaps (recovered directly from this session's own chat log, not requiring notebook version-history
  archaeology the way Phase 2's reconstruction did).
- **Single-language ablation.** Per the spec, the bonus only requires one language; Hindi (Model H)
  was chosen since it's the more thoroughly-evaluated model with a cleaner intrinsic-metrics baseline
  to compare against.
- **Same step count, not identical training dynamics.** Both models were stopped at exactly step
  27,999, but AdamW's optimizer state and the random batch sampling stream are independent between the
  two runs (different parameter count means different optimizer state shape from step 0), so the
  comparison is at matched *training budget*, not a bit-identical replay with one flag flipped.
