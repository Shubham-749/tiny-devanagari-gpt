# Phase 3 Report — Reasoning Finetuning, Attention Analysis, and Final Report

**Models:** Model H = Hindi (higher-resource), Model L = Nepali (lower-resource). Both are the same
decoder-only Transformer architecture from Phase 2, finetuned independently — no shared finetuning
data, tokenizer, vocabulary, or weights between the two, and no mixing of languages.

This report also consolidates the project as a whole (§7) per the assignment's requirement that
Phase 3's report cover the full pipeline, not just this phase's new work.

---

## 1. Deliverables map

| # | Required deliverable | Location |
|---|---|---|
| 1 | Reasoning data generation scripts | `scripts/reasoning_gen_lib.py` (shared engine), `hindi/finetune/generate_reasoning_data.py`, `nepali/finetune/generate_reasoning_data.py` |
| 2 | Finetuning code + configs | `hindi/finetune/reasoning_dataset.py`, `hindi/finetune/train.py` (same for `nepali/`); finetune hyperparameters in `hindi/configs/finetune_h.json` / `nepali/configs/finetune_l.json` (loaded via `train.py --finetune-config`, CLI flags override); model architecture reused from Phase 2's `*/configs/model_{h,l}.json` since finetuning doesn't change the model shape |
| 3 | Finetuned checkpoints (Drive links) | Model H: https://drive.google.com/drive/folders/1Z34MJ0Wum6xhC8sm5pJUImmtgtwxGYbU · Model L: https://drive.google.com/drive/folders/1Y-6oDpwj_zEuuiE2IAEPpcIeMtJFJgIt (also in top-level [`README.md`](../README.md#google-drive-links-large-artifacts)) |
| 4 | Finetuning logs / loss curves | `hindi/finetune/logs/finetune_log.csv` → `report/phase3/hindi/finetune_loss_curve.png` (same for `nepali/`) |
| 5 | Reasoning accuracy / exact-match results | `hindi/finetune/eval_reasoning.py` → `report/phase3/{hindi,nepali}/reasoning_eval_{pretrained,finetuned}.json` |
| 6 | Pretrain-vs-finetune attention comparison | `hindi/finetune/attention_compare.py` → `report/phase3/{hindi,nepali}/attention/` |
| 7 | Final comparison + error analysis | §5.3, §7 below |

---

## 2. Synthetic reasoning dataset

### 2.1 Design

Per the spec's requirement to *generate* (not download) a synthetic reasoning benchmark, each language's
dataset is produced by `scripts/reasoning_gen_lib.py` — a shared, language-agnostic templating engine
(sentence shapes, split strategy, RNG plumbing) driven entirely by per-language vocabulary objects
(`hindi/finetune/generate_reasoning_data.py` / `nepali/`'s own name pools, domain nouns, comparative
words). Sharing the *engine* but not the *content* mirrors Phase 1's shared `text_utils.py` cleaning
helpers — no wording, names, or generated examples are shared between the two languages.

Three reasoning tiers, matching the assignment's own examples:

| Tier | Shape | Example (Hindi) |
|---|---|---|
| 1 — pairwise relational | one comparative statement → who is bigger/smaller | "तनु की कीमत दिनेश से ज़्यादा है। कौन छोटा है?" → दिनेश |
| 2 — three-entity transitive chain | two chained statements (A>B, B>C) → superlative or direct A-vs-C relation | "संजय...पूजा से ज़्यादा...पूजा...दिनेश से ज़्यादा है। तीनों में सबसे लंबा कौन है?" → संजय |
| 3 — pairwise numeric | explicit values for two entities → who is bigger/smaller | "सीमा की मात्रा 81 इकाई है। पूजा की मात्रा 258 इकाई है। कौन बड़ा है?" → पूजा |

Five comparable domains per language (age/height/weight/price/quantity), each with its own noun,
possessive marker, and unit word, so phrasing varies naturally rather than reusing one generic template
everywhere. An "equal-trap" variant (`equal_trap_prob = 0.15`) injects tied values so the model can't
shortcut to "always answer the first-named entity" — answer is "बराबर" (Hindi) / "बराबर" (Nepali, same
loanword) in that case.

**A real grammar bug caught mid-build, worth noting for explainability:** the first draft of the shared
engine hardcoded Hindi-specific grammar directly into the template strings — the copula `है`, the
comparative postposition `से` ("than"), the conjunction `और` ("and"), and Hindi's separate-word
possessive spacing (`राम की`). Applied unchanged to Nepali, this would have silently produced
ungrammatical text (Nepali uses `छ`/`भन्दा`/`र`, and agglutinates its possessive onto the noun —
`रामको`, not `राम को`, a real typological difference, not a style choice). Both were fixed by
parameterizing the engine (`cfg.copula`, `cfg.than_word`, `cfg.and_word`, `cfg.attach_possessive`)
rather than hardcoding any one language's grammar into shared code, and verified afterward by
inspecting generated Nepali text directly for leftover Hindi particles (none found) and confirming the
possessive attaches correctly even in conjoined-pair sentences ("माया र गणेशको तौल बराबर छ").

### 2.2 Leakage control

Each dataset (6,000 train / 800 val / 800 test examples ×2 test variants, per language) is split along
two independent axes so evaluation can distinguish *why* a failure happens:

- **`test_a` (entity generalization):** ~20% of each language's name pool is held out entirely from
  training; `test_a` draws only from these unseen names, using the same phrasing the model was trained
  on.
- **`test_b` (template generalization):** one phrasing variant per tier (e.g. tier 1's "reverse"
  statement order, tier 2's direct-pairwise question instead of the trained superlative question) is
  excluded from training entirely and appears only in `test_b`, using names the model *has* seen.
- **`val`:** same names and phrasing as training, used only for early-stopping-style monitoring during
  finetuning.

This is a genuinely useful distinction in practice — see §5.2, where the two splits' failure patterns
turn out to be quite different.

---

## 3. Reasoning finetuning

### 3.1 Protocol

- Start from that language's own Phase 2 pretrained checkpoint (Hindi `checkpoint_27999.pt`, Nepali
  `checkpoint_28000.pt`) — weights only, warm-started; optimizer and LR schedule start fresh.
- Tokenizer/vocabulary kept fixed (unchanged from Phase 1/2), per the assignment's protocol.
- Each Q&A example is packed as `<bos> prompt answer <eos>` and the loss is **masked to the answer
  span** (plus its terminating `<eos>`) — `GPTLanguageModel.forward()` gained an `ignore_index: int =
  -100` parameter for this (standard PyTorch convention). The default never triggers during pretraining
  (ordinary next-token targets have no ignored positions), confirmed via both languages'
  `model/sanity_check.py` still passing unmodified after the change.
- Hyperparameters (recorded in `hindi/configs/finetune_h.json` / `nepali/configs/finetune_l.json`,
  identical for both languages): batch size 32, 3 epochs (561 steps over the 6,000-example train
  split), AdamW lr `5e-5`, weight decay `0.01`, linear warmup over 50 steps then cosine decay, gradient
  clipping at norm 1.0.
- Checkpointing: identical resumable format to pretraining (weights + optimizer + scheduler + step +
  config), and each checkpoint also bundles the finetune hyperparameters in its `config` payload so a
  run is fully reproducible from the checkpoint alone. Verified by an actual interrupt-and-resume test
  before the real run (see §8).
- Compute: run **locally** (this machine's Apple Silicon GPU via PyTorch's MPS backend), not Kaggle —
  the dataset is small enough (561 steps vs. Phase 2's 28,000) that a Kaggle GPU session wasn't needed;
  each language finished in about 4 minutes.

### 3.2 Loss curves

![Hindi finetuning loss](phase3/hindi/finetune_loss_curve.png)
![Nepali finetuning loss](phase3/nepali/finetune_loss_curve.png)

| | Model H (Hindi) | Model L (Nepali) |
|---|---|---|
| Val loss, step 0 | 10.94 | 11.37 |
| Val loss, step 560 (final) | 0.17 | 0.18 |

Both drop sharply in the first 50–100 steps then plateau — expected for a small, templated task once
the model learns the answer-extraction pattern. These are prompt-masked losses (answer tokens only),
not on the same scale as Phase 2's pretraining cross-entropy over full sequences.

---

## 4. Reasoning accuracy: pretrained vs. finetuned

`eval_reasoning.py` greedily decodes an answer for every `test_a`/`test_b` prompt (stopping at the
first `<eos>`; observed max answer length is 3 tokens so `max_new_tokens=8` gives ample headroom) and
scores exact string match against the ground-truth entity name or "बराबर".

| | Hindi test_a | Hindi test_b | Nepali test_a | Nepali test_b |
|---|---|---|---|---|
| **Pretrained** | 0.0% | 0.0% | 0.0% | 0.0% |
| **Finetuned** | **73.4%** | **51.6%** | **60.8%** | **50.9%** |

### 4.1 Tier breakdown (finetuned)

| Tier | Hindi test_a | Hindi test_b | Nepali test_a | Nepali test_b |
|---|---|---|---|---|
| 1 — pairwise relational | 99.6% | 15.6% | 80.4% | 13.0% |
| 2 — transitive chain | 98.2% | 100.0% | 81.2% | 100.0% |
| 3 — pairwise numeric | 14.5% | 41.8% | 14.5% | 42.1% |

---

## 5. Discussion and error analysis

### 5.1 Pretrained is 0% by construction, not by bug

Inspecting `incorrect_examples` in `reasoning_eval_pretrained.json` confirms the base LM isn't reasoning
incorrectly so much as not attempting the task format at all — it continues the *sentence pattern* it
saw during general-purpose pretraining rather than emitting a bare answer:

| Prompt | Expected | Pretrained output |
|---|---|---|
| "सीमा की मात्रा 81 इकाई है। पूजा की मात्रा 258 इकाई है। कौन बड़ा है?" | पूजा | "पूजा की मात्रा 258 इकाई है।" |
| "विजय की उम्र 72 साल है। पूजा की उम्र 67 साल है। कौन छोटा है?" | पूजा | "पूजा की उम्र 67 साल है।" |
| "तनु की कीमत दिनेश से ज़्यादा है। कौन छोटा है?" | दिनेश | "कौन सा है? कौन सा है?" |

This is exactly the expected zero-shot behavior for a model that has never seen a short-answer-extraction
format, and it's the right "before" picture for the comparison — the 0% isn't a floor imposed by task
difficulty, it's a floor imposed by *format mismatch*, which finetuning directly addresses.

### 5.2 Two very different generalization failures, same shape in both languages

The `test_a`/`test_b` split design (§2.2) pays off here: the two splits fail in *opposite* ways, and the
pattern is identical across both independently-trained languages, which is itself evidence this is a
property of the task/architecture rather than a corpus-specific artifact.

- **Tier 3 (numeric comparison) fails hardest on unseen entities** (~14–15% in `test_a`, both languages)
  **but recovers substantially with seen entities and unseen phrasing** (~42% in `test_b`). Inspecting
  `test_a`'s incorrect examples for tier 3 shows the model frequently answers "बराबर" (equal) even when
  the two stated values clearly differ, or names an entity that isn't even one of the two mentioned in
  the prompt:

  | Prompt | Expected | Finetuned prediction |
  |---|---|---|
  | "सीमा की मात्रा 81 इकाई है। पूजा की मात्रा 258 इकाई है। कौन बड़ा है?" | पूजा | बराबर |
  | "संजय का वज़न 80 किलोग्राम है। काजल का वज़न 28 किलोग्राम है। कौन छोटा है?" | काजल | बराबर |
  | "अनु की उम्र 83 साल है। सीमा की उम्र 34 साल है। कौन छोटा है?" | सीमा | रेखा *(not even a name in the prompt)* |

  This is evidence the model has **not learned general numeric-magnitude comparison** — it more likely
  memorized (name, value)→answer associations for the specific entities seen during training. New names
  make that shortcut fail outright (hence the ~14% floor, barely above chance for a 2-way-plus-equal
  answer space), while the same task with *familiar* names but an unfamiliar question phrasing
  (`test_b`) still lets the model fall back on whatever it actually learned about those entities,
  recovering to ~42%.

- **Tier 1's held-out "reverse" phrasing is the opposite story**: it generalizes almost perfectly to new
  entities (99.6% / 80.4% on `test_a`) but collapses on the held-out phrasing variant in `test_b`
  (15.6% / 13.0%) — a much larger drop than the corresponding phrasing change costs tier 3 (41.8% /
  42.1%, barely different from tier 3's `test_a` numbers). A superficial rewording of the same relation
  (stating the fact in terms of the *smaller* entity first instead of the *bigger* one) breaks the model
  far more than swapping in entirely new names does.

- **Tier 2's held-out question phrasing (`transitive_pair`, asking directly "A vs C" instead of the
  trained superlative question) generalizes perfectly — 100% in both languages' `test_b`.** This is the
  most encouraging result in the whole evaluation: it suggests the model learned the actual *transitive
  relation* between the chained entities (A > B > C implies A > C) robustly enough to answer a
  differently-phrased question about it, rather than only memorizing the training question's exact
  surface form.

Put together: **the model generalizes worst exactly where the task requires genuine numeric
magnitude comparison (tier 3), and best where it requires chaining an already-stated relation (tier
2)** — a plausible, evidence-backed distinction between "read off a relation that's already spelled out
in the text" (tiers 1 and 2, both largely solved) and "compute a comparison between two numbers" (tier
3, largely not solved) for a 25M-parameter model finetuned on 6,000 examples.

### 5.3 Hindi vs. Nepali on the reasoning task

Hindi outperforms Nepali specifically on `test_a` (unseen entities) for tiers 1 and 2 — 99.6%/98.2% vs.
80.4%/81.2% — while both languages land at essentially the same accuracy on `test_b` and on tier 3
throughout. Phase 2's two intrinsic metrics don't agree on which model is "better" (Hindi has lower
perplexity, Nepali has lower bits-per-byte — see §7.1 for why they disagree), so this specific reasoning
gap is better attributed to Hindi's lower tokenizer fertility (1.385 vs. 1.592 tokens/word, Phase 1 §6)
giving its pretrained checkpoint a more robust general-language foundation to generalize from, rather
than to the finetuning setup itself, which is symmetric in size and structure across both languages by
construction.

---

## 6. Attention analysis: pretrained vs. finetuned

`attention_compare.py` reuses Phase 2's `eval/attention_analysis.py` extraction/entropy/distance/heatmap
helpers directly (imported, not duplicated) but points them at real comparative-reasoning prompts (one
per tier, from `test_a`) run through *both* checkpoints, so heatmaps and summary statistics are directly
comparable. Full heatmaps (3 example prompts × early layer 0 + late layer 7 × all 8 heads ×
{pretrained, finetuned} = 96 PNGs per language) are in `report/phase3/{hindi,nepali}/attention/`.

### 6.1 Per-layer entropy / mean attention distance, pretrained → finetuned

| Layer | Hindi entropy | Hindi distance | Nepali entropy | Nepali distance |
|---|---|---|---|---|
| 0 | 1.829 → 1.817 | 5.20 → 5.12 | 1.868 → 1.894 | 5.44 → 5.30 |
| 1 | 1.716 → 1.835 | 5.25 → 4.98 | 1.797 → 1.822 | 5.48 → 5.42 |
| 2 | 1.581 → 1.587 | 4.29 → 3.55 | 1.671 → 1.701 | 5.32 → 5.12 |
| 3 | 1.571 → 1.444 | 3.71 → 3.28 | 1.534 → 1.478 | 2.87 → 2.76 |
| 4 | 1.239 → 1.133 | 2.80 → 2.40 | 1.542 → 1.436 | 3.10 → 2.82 |
| 5 | 1.224 → 1.163 | 3.60 → 3.51 | 1.217 → 1.258 | 3.30 → 2.98 |
| 6 | 1.151 → 1.056 | 6.12 → 5.62 | 1.189 → 1.143 | 5.78 → 5.39 |
| 7 | 1.321 → 1.188 | 5.65 → 5.47 | 1.463 → 1.312 | 5.98 → 5.59 |

(Note: these absolute entropy/distance values are lower than Phase 2's pretraining-time table — expected,
since these are computed over short reasoning prompts (a few dozen tokens) rather than full
256-token pretraining windows, which mechanically caps how far attention *can* spread.)

### 6.2 Discussion

**Mean attention distance decreases in nearly every layer after finetuning, in both independently
finetuned models** (the only exceptions are Hindi layer 1 and, marginally, layer 5, where distance still
drops but entropy ticks up slightly). Entropy moves in the same direction in most layers too, though
less consistently (Nepali layers 0, 1, 2, and 5 show a small entropy *increase*). Taken together, this is
consistent with the model's heads becoming **somewhat more local/focused** during finetuning — plausible
given the reasoning task requires attending precisely to specific comparison words and entity mentions
("ज़्यादा"/"कम", the two named entities) rather than integrating broad context the way open-ended
language modeling does. The effect is real but modest in magnitude (typically 5–15% relative change per
layer), which fits a finetune that only ran 561 steps and touched every weight rather than specializing
a narrow subset of heads dramatically. Layer 3–4 (Hindi) and layer 4 (Nepali) — already each model's
*most* local/lowest-entropy layer pre-finetuning, per Phase 2 §7.1 — sharpen the most, suggesting
finetuning reinforces an inductive bias the pretrained model already had rather than creating a new one
from scratch.

---

## 7. Consolidated project comparison

### 7.1 How did data scale and quality differ between Model H and Model L?

Nepali actually has the *larger* corpus by tokenizer-measured tokens (545.3M vs. Hindi's 490.3M,
Phase 1 §5) and a comparable manual fraction (21.69% vs. 21.81%) — so "lower-resource" here is not about
raw token count, which was intentionally targeted at ~500M for both. The real quality/resource gap shows
up elsewhere: Nepali's tokenizer has higher fertility (1.592 vs. 1.385 tokens/word, Phase 1 §6) and lower
top-*k* piece coverage (top-1000 pieces cover 59.5% of held-out tokens vs. Hindi's 67.9%), meaning
Nepali's vocabulary budget is spread more thinly over less-repetitive subword pieces — a real
lower-resource signal despite the token-count parity. This shows up consistently downstream: Nepali's
pretraining perplexity is higher (35.91 vs. 30.10, though this specific metric is fertility-biased — see
below), and its Phase 3 reasoning accuracy trails Hindi's specifically where the task demands
generalizing beyond memorized entities (tier 1/2 `test_a`, §5.3).

### 7.2 How do language-modeling and reasoning results compare across the two resource tiers?

The two intrinsic LM metrics disagree about which model is "better," and that disagreement is itself
informative. Hindi has lower **perplexity** (30.10 vs. 35.91) but Nepali has lower **bits-per-byte**
(0.4559 vs. 0.5325, Phase 2 §5) — perplexity is a per-token metric and rewards Hindi's lower-fertility
tokenizer, while BPB normalizes by raw byte count and is the fairer comparison once that tokenizer
difference is accounted for. Read together, the two pretrained models compress their own held-out text
about equally well *per byte of real text*, despite Nepali's higher fertility. Phase 3's reasoning
results tell a more one-sided story: Hindi's finetuned accuracy is higher on 3 of 4 test conditions,
and the gap is concentrated specifically in the entity-generalization split (§5.3) — suggesting that
whatever gap exists between the two models surfaces more clearly under a generalization-demanding task
than under the intrinsic LM metrics that Phase 2 evaluated.

### 7.3 What tokenizer / corpus factors most affected the lower-resource model?

Tokenizer fertility, not raw corpus size, is the recurring factor: Nepali's 1.592 tokens/word (vs.
Hindi's 1.385) means the *same* 256-token context window and the *same* number of training steps cover
less actual text for Nepali than for Hindi, and the same effect compounds in Phase 3 — Nepali prompts and
answers tokenize slightly longer on average (observed max answer length was the same 3 tokens for both,
but mean prompt+answer length ran marginally higher for Nepali in the pre-finetuning token-length check
used to size `max_len=48`). Given both models were trained/finetuned for the same number of steps, this
fertility gap means Nepali's pretrained checkpoint had marginally less linguistic signal per training
step to build on before finetuning ever started — a compounding, not merely additive, resource
disadvantage.

### 7.4 What evidence explains the observed differences?

Three independent pieces of evidence converge on the same explanation, rather than one number in
isolation:

1. **Tokenizer fertility** (Phase 1, measured before either model was trained) predicts a resource gap
   for Nepali that has nothing to do with corpus size, since Nepali's corpus is actually larger.
2. **Pretraining perplexity/BPB** (Phase 2) shows the gap is metric-dependent, not absolute — Nepali is
   worse on the fertility-sensitive metric and *better* on the fertility-normalized one, consistent with
   (1) being the actual driver rather than a genuine quality gap in the underlying corpus.
3. **Reasoning generalization** (Phase 3, this report) shows the gap re-emerges, but *only* on the
   specific evaluation condition that demands generalizing to unseen entities (§5.3) — exactly where a
   less linguistically-robust pretrained foundation would be expected to show through, and not on
   conditions (`test_b`, tier 2) where the underlying relation could be read off more directly.

The consistent thread across all three phases is that Nepali's tokenizer fertility, not its corpus size
or its finetuning setup (identical to Hindi's by construction), is the best-supported explanation for
where and when the resource-tier gap actually appears.

---

## 8. Known limitations / notes for the grader

- **Real pretrained checkpoints were briefly broken on Drive, found and fixed during this phase (not a
  Phase 3 deliverable gap, but worth being explicit about).** Both Phase 2 checkpoint Drive folders had
  somehow ended up holding the *exploded internal contents* of the `.pt` zip archive (400+ individually
  numbered files) rather than the single file itself — confirmed via `gdown`'s folder listing for both
  languages. The actual, still-zipped originals were found locally and re-uploaded; both new links were
  re-verified end-to-end (downloaded fresh, `torch.load`, loaded into `GPTLanguageModel`, forward pass)
  before finetuning proceeded. This was caught and fixed on `phase-2` directly (deadline was extended to
  7 Sep 2026, so the branch was still open) rather than only patched forward on `phase-3`.
- **Finetuning ran locally, not on Kaggle**, a deliberate deviation from Phase 2's compute setup: 561
  steps over 6,000 small examples is orders of magnitude cheaper than Phase 2's 28,000-step, 500M-token
  pretraining runs, and finished in ~4 minutes per language on this machine's GPU. Checkpoint-resume was
  still verified (not just implemented) via an actual interrupt-and-resume test against a locally-built
  placeholder checkpoint before running against the real one.
- **Answer-only exact match, not free-form generation scoring.** Because the finetuning target is a
  short extractive answer (an entity name or "बराबर"), accuracy is scored by exact string match on the
  greedily-decoded answer span, not BLEU/chrF/ROUGE-L (those remain the Phase 2 generation-quality
  metrics, evaluated on open-ended continuations, and aren't the right tool for a closed-answer task).
- **`test_a`/`test_b` are two disjoint 800-example test sets, not one 1,600-example set** — deliberately
  not pooled into one "test accuracy" number, since the whole point of the split (§2.2) is that pooling
  them would hide the very different failure modes documented in §5.2.
- A ~1.4% duplicate-prompt rate exists within each language's 6,000-example train set (small
  combinatorial space of 40 names × 5 domains × a few template variants) — cosmetic, not corrected, since
  deduplicating would have added generator complexity disproportionate to the effect size.
- The uploaded finetuned checkpoints were trained with `train.py`'s argparse defaults, which are the
  exact values now recorded in `configs/finetune_{h,l}.json` — so the checkpoints themselves predate
  the `--finetune-config` wiring and don't carry the bundled-hyperparameter metadata that a fresh run
  would. The hyperparameters are unchanged and fully documented (in those JSON configs, §3.1, and §9);
  re-running purely to embed the metadata wasn't worth the compute.

---

## 9. Reproduction steps

```bash
# Generate the reasoning datasets (deterministic, seed=42 -- reproduces byte-for-byte)
python hindi/finetune/generate_reasoning_data.py
python nepali/finetune/generate_reasoning_data.py

# Finetune (warm-starts from the Phase 2 pretrained checkpoint; first run needs --init-checkpoint)
python hindi/finetune/train.py \
    --init-checkpoint hindi/train/checkpoints/checkpoint_27999.pt \
    --data-dir hindi/data/processed/reasoning --config hindi/configs/model_h.json \
    --tokenizer hindi/tokenizer/hindi_bpe.model --ckpt-dir hindi/finetune/checkpoints \
    --finetune-config hindi/configs/finetune_h.json

# Reasoning accuracy (run once per checkpoint to compare pretrained vs. finetuned)
python hindi/finetune/eval_reasoning.py \
    --checkpoint hindi/finetune/checkpoints/checkpoint_560.pt --config hindi/configs/model_h.json \
    --tokenizer hindi/tokenizer/hindi_bpe.model --data-dir hindi/data/processed/reasoning \
    --out report/phase3/hindi/reasoning_eval_finetuned.json

# Pretrained-vs-finetuned attention comparison
python hindi/finetune/attention_compare.py \
    --pretrained-checkpoint hindi/train/checkpoints/checkpoint_27999.pt \
    --finetuned-checkpoint hindi/finetune/checkpoints/checkpoint_560.pt \
    --config hindi/configs/model_h.json --tokenizer hindi/tokenizer/hindi_bpe.model \
    --data-dir hindi/data/processed/reasoning --out-dir report/phase3/hindi/attention

# Finetuning loss curve
python hindi/eval/plot_loss_curve.py \
    --log-path hindi/finetune/logs/finetune_log.csv --out report/phase3/hindi/finetune_loss_curve.png \
    --title "Model H (Hindi) reasoning finetuning loss"
```

(Nepali follows the identical sequence with `nepali/` paths, `checkpoint_28000.pt`, and its own
finetuned `checkpoint_560.pt`.)

**Finetuned checkpoint links (Google Drive):**
- Model H (Hindi), `checkpoint_560.pt`: https://drive.google.com/drive/folders/1Z34MJ0Wum6xhC8sm5pJUImmtgtwxGYbU
- Model L (Nepali), `checkpoint_560.pt`: https://drive.google.com/drive/folders/1Y-6oDpwj_zEuuiE2IAEPpcIeMtJFJgIt

(Also linked from the top-level [`README.md`](../README.md#google-drive-links-large-artifacts), alongside
the pretrained checkpoints, raw/processed corpora, and tokenizer links from Phases 1–2.)
