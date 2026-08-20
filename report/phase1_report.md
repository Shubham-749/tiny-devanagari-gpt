# Phase 1 Report — Data Collection and Tokenizer Construction

**Models:** Model H = Hindi (higher-resource), Model L = Nepali (lower-resource, allowed list). Both Devanagari script, chosen so preprocessing/cleaning code (`scripts/text_utils.py`) is genuinely shared without any language leakage — the two corpora, tokenizers, and vocabularies remain fully independent.

**Language selection justification:** Hindi has the largest volume of readily available Devanagari text online (Wikipedia, Wikisource, major news portals), making it a natural higher-resource choice. Nepali was chosen from the required lower-resource list because it is also Devanagari-script (so the same cleaning/filtering code applies without modification) and has an active, scrapable Nepali-language news ecosystem (Setopati, Ratopati, Baahrakhari, Onlinekhabar), which made it realistic to clear the manual-collection floor within the one-week Phase 1 window.

---

## 1. Deliverables map

| # | Required deliverable | Location |
|---|---|---|
| 1 | Dataset collection scripts (both languages) | `hindi/data/raw/scrape_*.py`, `nepali/data/raw/scrape_*.py`, `scripts/scrape_wikimedia.py`, `scripts/download_public_corpus.py`, `scripts/process_fineweb_parquet.py` |
| 2 | Dataset preprocessing pipelines | `scripts/build_corpus.py`, `scripts/text_utils.py`, `scripts/http_utils.py` |
| 3 | Per-language dataset statistics reports | `hindi/data/processed/stats.md` (+ `manual/`, `public/`, `combined/` sub-reports), `nepali/data/processed/stats.md` (same layout); summarized in §4 below |
| 4 | Per-language train/val/test splits | `hindi/data/processed/{manual,public}/{train,val,test}.txt`, `nepali/data/processed/{manual,public}/{train,val,test}.txt` (see §3 for split methodology; `combined/` is regenerable per its `README.txt` rather than triplicated on disk) |
| 5 | Tokenizer training code (both languages) | `scripts/train_tokenizer.py` |
| 6 | Vocabulary files (one per language) | `hindi/tokenizer/hindi_bpe.vocab`, `nepali/tokenizer/nepali_bpe.vocab` |
| 7 | Tokenizer model files (one per language) | `hindi/tokenizer/hindi_bpe.model`, `nepali/tokenizer/nepali_bpe.model` |

Large raw/processed data directories are gitignored (`hindi/data/raw/*`, `hindi/data/processed/*`, same for `nepali/`, except the `.py` scripts and `.gitkeep`s) — per the assignment's "do not commit large binary artifacts to git" rule. Both languages' full raw/processed corpora are uploaded to Google Drive, linked from the top-level [`README.md`](../README.md#google-drive-links-large-artifacts) (Nepali's is split across 4 sub-folders due to a parallel-upload race creating duplicate same-named parent folders on Drive — each is linked individually in the README, with contents verified byte-for-byte against the local originals before local cleanup).

---

## 2. Data collection

### 2.1 Manual collection (≥20% requirement)

"Manual" here means scraped and cleaned by our own code, not pulled from a pre-packaged dataset — each scraper checks `robots.txt`, uses a descriptive identifying User-Agent, and rate-limits itself per-site.

**Hindi (`hindi/data/raw/`):**

| Source | Script | Method |
|---|---|---|
| hi.wikisource.org | `scripts/scrape_wikimedia.py --domain hi.wikisource.org` | MediaWiki API, alphabetical namespace walk, resumable cursor |
| hi.wikibooks.org | same script, `--domain hi.wikibooks.org` | same |
| hi.wikiquote.org | same script, `--domain hi.wikiquote.org` | same |
| hi.wikipedia.org | same script, `--domain hi.wikipedia.org` | same, exhausted at 53,521 docs |
| Prabhat Khabar | `scrape_prabhatkhabar.py` | category discovery + pagination |
| ABP Live | `scrape_abplive.py` | category discovery + pagination |

(`scrape_pib_hindi.py` was written but abandoned as a source — pib.gov.in sits behind an Akamai WAF that started blocking even slow, single-threaded requests mid-session; retrying past that reads as bot-detection evasion, so this source was dropped rather than worked around.)

**Nepali (`nepali/data/raw/`):**

| Source | Script | Method |
|---|---|---|
| ne.wikipedia.org | `scripts/scrape_wikimedia.py --domain ne.wikipedia.org` | MediaWiki API walk, exhausted at 25,086 docs ("reached end of main namespace") |
| Setopati | `scrape_setopati.py` | category pagination (`robots.txt`-derived category list) |
| Ratopati | `scrape_ratopati.py` | ID-range walk, honors mandatory 20s `Crawl-delay` from `robots.txt` |
| Onlinekhabar | `scrape_onlinekhabar.py` | category discovery + pagination |
| Baahrakhari | `scrape_baahrakhari.py` | ID-range walk (bare `/detail/<id>` resolves directly, no redirect) |

All scrapers use `http_utils.get_with_retry` (retries on connection errors/timeouts only) and write a `manifest.jsonl` alongside their `.txt` output files, recording a content hash per accepted document so re-runs and cross-source dedup are cheap.

### 2.2 Public collection (remaining ~80%)

Source: `HuggingFaceFW/fineweb-2`, configs `hin_Deva` / `npi_Deva` (a modern Parquet-based multilingual web corpus; the originally-planned `cc100` no longer loads under current `datasets` versions, and `oscar-corpus/OSCAR-2301` requires gated auth, so fineweb-2 was substituted).

Row-by-row streaming via the `datasets` library measured at ~2s/row — far too slow to reach hundreds of millions of characters in the time available. We switched to downloading the underlying Parquet file directly (`huggingface_hub`) and processing it locally with `pyarrow` (`scripts/process_fineweb_parquet.py`), which removed the per-row network round-trip and made bulk processing near-instant once the file was on disk. Both `download_public_corpus.py` (streaming path, kept for smaller/quick pulls) and `process_fineweb_parquet.py` (bulk local path, used for the actual production run) write the same shard + manifest format so `build_corpus.py` can consume either.

Every public document is checked against the manual corpus's content hashes (`--exclude-manifest`) before being accepted, so fineweb-2's own Wikipedia-derived text can't silently double-count against what our own Wikipedia scraper already collected. Measured overlap was negligible for both languages (Hindi: excluded before counting; Nepali: 2 documents out of 871,569 processed).

---

## 3. Preprocessing pipeline

`scripts/build_corpus.py` is the single place cleaning happens, applied identically regardless of origin (manual or public):

1. **Unicode normalization** (`text_utils.normalize_unicode`).
2. **Minimum length filter** — documents under 200 characters are dropped.
3. **Script-purity filter** (`text_utils.is_mostly_devanagari`) — drops documents that aren't majority-Devanagari, catching stray English/mixed-script pages.
4. **Global exact-duplicate removal** — SHA256 content hash, deduplicated across *all* sources together (manual and public share one hash pool), not per-source.

Public data additionally passes a lighter pre-filter (100-char minimum + Devanagari check) at ingestion time in `process_fineweb_parquet.py`, before the full pipeline above runs — this avoids writing obvious junk to intermediate shard files, but every document still goes through the same final `clean_and_dedup` pass as manual data.

**Manual-fraction balancing (`cap_public_chars`):** an early, uncapped build showed a real risk of the ≥20% manual floor being diluted below requirement once the full public pull was folded in (public data is naturally much larger in volume). `build_corpus.py --public-max-chars N` truncates public-origin documents (keeping all manual documents) once total public characters reach `N`, calibrated per language to target a ~20.5% manual fraction by characters — comfortably above the 20% floor without discarding public volume unnecessarily. This was verified empirically to hold (and, in both languages, to actually undersell the true token-based fraction — see §5).

**Splitting:** train/val/test = 90/5/5, one global shuffle with a fixed seed (`seed=42`) assigns every document's split once, so the same document lands in the same split whether viewed via `manual/`, `public/`, or `combined/`. This prevents any tokenizer/eval leakage between the data the tokenizer trains on and the held-out slices used for evaluation.

Output layout, per language, under `data/processed/`:
- `manual/` — manually-collected documents only (train/val/test.txt + stats.md)
- `public/` — downloaded-corpus documents only (same layout)
- `combined/` — the actual tokenizer/Phase-2-training input; stats only, text regenerated on demand (`cat manual/X.txt public/X.txt > X.txt`, see `combined/README.txt`) rather than stored a third time
- `docs.jsonl` — full per-document provenance (hash, source, origin, split) for re-splitting without re-scraping
- `stats.md` — top-level manual-vs-public summary

This three-way split was a deliberate choice for viva-demonstrability: the ≥20% manual requirement is something a grader can point at in a folder listing, not just a number in a stats file.

---

## 4. Dataset statistics

### 4.1 Hindi (Model H)

| bucket | docs | chars | % of combined chars |
|---|---|---|---|
| manual | 152,380 | 410,870,915 | 20.5% |
| public | 619,267 | 1,593,377,289 | 79.5% |
| **combined** | **771,647** | **2,004,248,204** | **100%** |

Manual sources breakdown (chars): wikisource 50.1M, wikibooks 17.0M, wikiquote 6.4M, wikipedia 133.6M, prabhatkhabar 37.8M, abplive 166.1M.

Combined split sizes: train 694,483 docs / 1,803,344,020 chars; val 38,582 docs / 100,938,284 chars; test 38,582 docs / 99,965,900 chars.

### 4.2 Nepali (Model L)

| bucket | docs | chars | % of combined chars |
|---|---|---|---|
| manual | 200,215 | 473,756,164 | 20.5% |
| public | 842,233 | 1,837,288,028 | 79.5% |
| **combined** | **1,042,448** | **2,311,044,192** | **100%** |

Manual sources breakdown (chars): setopati 139.9M, ratopati 29.4M, wikipedia 53.0M, onlinekhabar 84.9M, baahrakhari 166.4M.

Combined split sizes: train 938,204 docs / 2,080,943,111 chars; val 52,122 docs / 114,514,455 chars; test 52,122 docs / 115,586,626 chars.

Neither language fell short of the ~500M-token target — see §5 for the real (tokenizer-measured) counts, which land at 490.3M (Hindi) and 545.3M (Nepali).

---

## 5. Manual-fraction requirement — real token-based verification

Character counts are only a proxy for tokens. Since manual news/literary prose and public web text tokenize differently (different fertility), we re-verified the manual fraction by actually encoding every split, in both buckets, with each language's trained tokenizer — not by trusting the character-based 20.5% estimate above.

| | Hindi | Nepali |
|---|---|---|
| Manual tokens | 106,923,691 | 118,249,078 |
| Public tokens | 383,419,851 | 427,023,703 |
| **Total tokens** | **490,343,542** | **545,272,781** |
| **Real manual fraction** | **21.81%** | **21.69%** |

Both real fractions came out *higher* than the character-based 20.5% estimate (manual text has lower fertility per character than public web text in both languages), so the ≥20% requirement is met with a genuine, measured margin rather than an assumption.

---

## 6. Tokenizer training

Method: SentencePiece BPE (`scripts/train_tokenizer.py`), trained from scratch per language (`character_coverage=0.9995`, explicit `<pad>/<bos>/<eos>/<unk>` ids 0–3), no pretrained tokenizer used. Each language's tokenizer trains only on that language's own `combined` train split (manual + public files passed directly to SentencePiece's multi-file `input`, or concatenated first) — vocabularies are never shared between Model H and Model L.

**Vocabulary size — 10,000 (not 32,000):** the assignment's guidance is "tens of thousands," but per the course doubts thread we set vocabulary size to 10,000 to keep the embedding/output-projection parameter share reasonable against the ~25M-parameter budget planned for Phase 2, rather than defaulting to a larger vocabulary that would eat disproportionately into that budget. Fertility and UNK rate below confirm 10K is not too small for either corpus.

| | Hindi | Nepali |
|---|---|---|
| Vocabulary size | 10,000 | 10,000 |
| Held-out eval docs | 40,464 | 52,149 |
| Fertility (tokens/word) | 1.385 | 1.592 |
| Avg. characters/token | 3.680 | 4.242 |
| UNK rate | 0.1129% | 0.1700% |
| Unique pieces used (of 10,000) on held-out val | 9,992 | 9,996 |
| Top-10 pieces' coverage of held-out tokens | 17.58% | 12.25% |
| Top-100 pieces' coverage | 37.55% | 26.61% |
| Top-1000 pieces' coverage | 67.92% | 59.54% |

Nepali's higher fertility (1.592 vs 1.385) and lower top-k coverage are consistent with it being the lower-resource language: proportionally more of its vocabulary budget goes to less-common subword pieces because there's a smaller, less repetitive corpus to amortize the vocabulary over. Both UNK rates are well under 0.2%, so 10K is adequate coverage for both languages.

**Most frequent pieces** (held-out val, both buckets) — sane, expected function words/punctuation for both languages:
- Hindi: `▁के` (2.72%), `।` (2.18%), `▁है` (2.14%), `▁में` (2.05%), `,` (1.88%), `▁की` (1.63%), `▁से` (1.30%), `▁को` (1.27%), `▁और` (1.23%)
- Nepali: `।` (3.78%), `,` (1.91%), `▁र` (1.23%), `▁छ` (1.11%), `को` (0.94%), `मा` (0.78%), `का` (0.69%), `ले` (0.63%), `▁पनि` (0.61%)

**Example tokenizations** (full lists with more examples in `hindi/tokenizer/hindi_bpe_report.md` / `nepali/tokenizer/nepali_bpe_report.md`):

Hindi: `अखिल अरब आन्दोलन ...` → `['▁अखिल', '▁अरब', '▁आन्दोलन', '▁--', 'इस', '▁आन्दोलन', '▁का', '▁लक्ष्य', '▁है', ...]`

Nepali: `निजी क्षेत्रको अन्तर्राष्ट्रिय हवाईसेवा प्रदायक हिमालय एयरलाइन्सले ...` → `['▁निजी', '▁क्षेत्रको', '▁अन्तर्राष्ट्रिय', '▁हवाई', 'सेवा', '▁प्रदायक', '▁हिमालय', '▁एयरलाइन्', 'सले', ...]`

---

## 7. Known limitations / notes for the grader

- PIB Hindi (`scrape_pib_hindi.py`) is present but unused as a data source — dropped after its WAF started blocking requests mid-session (see §2.1). Kept in the repo since the code itself is valid and the issue is documented, not a bug.
- Raw manual `.txt` files are kept on disk (and gitignored, uploaded to Drive) for both languages, so the "what did raw scraped text actually look like" question is answerable without re-running scrapers. Public raw data is kept only as a `manifest.jsonl` (content hashes + per-doc stats) post-processing — the full raw shard `.jsonl` files were deleted after `build_corpus.py` consumed them, purely for local disk-space reasons; the full processed public text remains in `public/*.txt`.
- `combined/train.txt` / `val.txt` / `test.txt` are not persisted on disk (only `combined/stats.md` + a regeneration `README.txt`) to avoid a third full copy of ~2–2.3GB of text per language; they're trivially regenerable via `cat` and were materialized temporarily just for tokenizer training, then deleted.

---

## 8. Reproduction steps (summary — see top-level README for the full version)

```bash
# 1. Manual collection (repeat per source, both languages)
python3 scripts/scrape_wikimedia.py --domain hi.wikisource.org --out hindi/data/raw/wikisource
python3 hindi/data/raw/scrape_abplive.py --out hindi/data/raw/abplive
python3 nepali/data/raw/scrape_setopati.py --pages-per-category 400 --out nepali/data/raw/setopati
# ... (see §2.1 tables for the full source list per language)

# 2. Public collection
python3 scripts/process_fineweb_parquet.py --parquet-file <downloaded fineweb-2 parquet> \
  --target-chars <N> --exclude-manifest <manual manifests...> --out hindi/data/raw/fineweb2

# 3. Build corpus (clean, dedup, cap, split)
python3 scripts/build_corpus.py --raw-dir hindi/data/raw --out-dir hindi/data/processed \
  --manual-sources wikisource,wikibooks,wikiquote,wikipedia,prabhatkhabar,abplive \
  --public-sources fineweb2 --val-frac 0.05 --test-frac 0.05 --public-max-chars <N>

# 4. Train tokenizer
python3 scripts/train_tokenizer.py --train-file hindi/data/processed/combined/train.txt \
  --model-prefix hindi/tokenizer/hindi_bpe --vocab-size 10000
```

(Nepali follows the identical sequence with `nepali/` paths and its own five manual sources.)
