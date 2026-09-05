"""Shared scaffolding for generating synthetic comparative-reasoning finetune data.

This module holds only language-agnostic templating logic (sentence shapes, split
strategy, RNG plumbing). All actual vocabulary -- entity names, domain words,
comparative adjectives -- is supplied per language by the caller, so the Hindi and
Nepali datasets produced from it share no content, only generation machinery
(same precedent as the shared cleaning helpers in text_utils.py from Phase 1).

Three reasoning tiers, matching the project spec's examples:
  tier1 -- pairwise relational statement ("A is older than B") -> who is bigger/smaller.
  tier2 -- three-entity transitive chain (A>B, B>C) -> superlative or direct A-vs-C relation.
  tier3 -- pairwise numeric statement (explicit values) -> who is bigger/smaller.

Each tier has two phrasing variants. One variant per tier is held out of training
entirely and only appears in the "template-generalization" test split, so the test
set can distinguish two different generalization failures: unseen entity names
(test_a) vs. unseen phrasing of the same underlying task (test_b).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Domain:
    """One comparable quantity (age, height, ...) with its language-specific words."""

    key: str
    possessive: str  # e.g. Hindi "की"/"का" (agrees with the possessed noun's gender)
    noun: str  # e.g. "उम्र"
    bigger_word: str  # e.g. "ज़्यादा" / comparative adjective meaning "more/bigger"
    smaller_word: str
    bigger_superlative: str  # e.g. "सबसे बड़ा"
    smaller_superlative: str
    unit: str  # e.g. "साल" -- used only in tier3's explicit-value sentences
    val_range: tuple[int, int]


@dataclass
class LanguageReasoningConfig:
    lang_name: str
    names: list[str]
    domains: list[Domain]
    than_word: str  # e.g. Hindi "से", Nepali "भन्दा" -- comparative "than"
    and_word: str  # e.g. Hindi "और", Nepali "र"
    copula: str  # e.g. Hindi "है", Nepali "छ" -- 3rd person singular present "is"
    question_who_bigger: str  # e.g. "कौन बड़ा है?"
    question_who_smaller: str
    question_who_between: str  # takes 2 positional {} slots for the two entity names
    question_superlative_template: str  # takes 1 positional {} slot for the superlative phrase
    answer_equal: str  # e.g. "बराबर"
    attach_possessive: bool = False  # True for Nepali ("रामको"), False for Hindi ("राम की")
    heldout_name_frac: float = 0.2
    equal_trap_prob: float = 0.15


def _possessive_phrase(cfg: "LanguageReasoningConfig", entity: str, domain: Domain) -> str:
    """Combine an entity name with the domain's possessive marker.

    Nepali agglutinates the possessive postposition onto the noun ("रामको"),
    while Hindi keeps it as a separate word ("राम की") -- a real typological
    difference between the two languages, not just a spacing style choice.
    """
    if cfg.attach_possessive:
        return f"{entity}{domain.possessive}"
    return f"{entity} {domain.possessive}"


@dataclass
class Example:
    tier: int
    template_id: str
    domain: str
    entities: list[str]
    text: str  # the fact statement(s)
    question: str
    answer: str

    def as_record(self) -> dict:
        return {
            "tier": self.tier,
            "template_id": self.template_id,
            "domain": self.domain,
            "entities": self.entities,
            "prompt": f"{self.text} {self.question}",
            "answer": self.answer,
        }


def _gen_tier1(rng: random.Random, cfg: LanguageReasoningConfig, domain: Domain,
               names: list[str], variant: str) -> Example:
    a, b = rng.sample(names, 2)
    equal = rng.random() < cfg.equal_trap_prob
    ask_bigger = rng.random() < 0.5
    question = cfg.question_who_bigger if ask_bigger else cfg.question_who_smaller

    if equal:
        text = f"{a} {cfg.and_word} {_possessive_phrase(cfg, b, domain)} {domain.noun} बराबर {cfg.copula}।"
        answer = cfg.answer_equal
    elif variant == "forward":
        text = f"{_possessive_phrase(cfg, a, domain)} {domain.noun} {b} {cfg.than_word} {domain.bigger_word} {cfg.copula}।"
        answer = a if ask_bigger else b
    else:  # "reverse" -- same fact, B stated first, smaller-word phrasing
        text = f"{_possessive_phrase(cfg, b, domain)} {domain.noun} {a} {cfg.than_word} {domain.smaller_word} {cfg.copula}।"
        answer = a if ask_bigger else b

    return Example(1, f"t1_{variant}", domain.key, [a, b], text, question, answer)


def _gen_tier2(rng: random.Random, cfg: LanguageReasoningConfig, domain: Domain,
               names: list[str], variant: str) -> Example:
    a, b, c = rng.sample(names, 3)  # established order: a > b > c
    fact = f"{_possessive_phrase(cfg, a, domain)} {domain.noun} {b} {cfg.than_word} {domain.bigger_word} {cfg.copula}। " \
           f"{_possessive_phrase(cfg, b, domain)} {domain.noun} {c} {cfg.than_word} {domain.bigger_word} {cfg.copula}।"

    if variant == "superlative":
        ask_bigger = rng.random() < 0.5
        sup = domain.bigger_superlative if ask_bigger else domain.smaller_superlative
        question = cfg.question_superlative_template.format(sup)
        answer = a if ask_bigger else c
    else:  # "transitive_pair" -- direct A-vs-C relation, held out of training
        question = cfg.question_who_between.format(a, c)
        answer = a

    return Example(2, f"t2_{variant}", domain.key, [a, b, c], fact, question, answer)


def _gen_tier3(rng: random.Random, cfg: LanguageReasoningConfig, domain: Domain,
               names: list[str], variant: str) -> Example:
    a, b = rng.sample(names, 2)
    lo, hi = domain.val_range
    equal = rng.random() < cfg.equal_trap_prob
    val_a = rng.randint(lo, hi)
    val_b = val_a if equal else rng.randint(lo, hi)
    while not equal and val_b == val_a:
        val_b = rng.randint(lo, hi)
    ask_bigger = rng.random() < 0.5
    question = cfg.question_who_bigger if ask_bigger else cfg.question_who_smaller

    s_a = f"{_possessive_phrase(cfg, a, domain)} {domain.noun} {val_a} {domain.unit} {cfg.copula}।"
    s_b = f"{_possessive_phrase(cfg, b, domain)} {domain.noun} {val_b} {domain.unit} {cfg.copula}।"
    text = f"{s_a} {s_b}" if variant == "forward" else f"{s_b} {s_a}"

    if equal:
        answer = cfg.answer_equal
    elif val_a > val_b:
        answer = a if ask_bigger else b
    else:
        answer = b if ask_bigger else a

    return Example(3, f"t3_{variant}", domain.key, [a, b], text, question, answer)


_TIER_GENERATORS = {1: _gen_tier1, 2: _gen_tier2, 3: _gen_tier3}
_TRAIN_VARIANT = {1: "forward", 2: "superlative", 3: "forward"}
_HELDOUT_VARIANT = {1: "reverse", 2: "transitive_pair", 3: "reverse"}


def build_dataset(cfg: LanguageReasoningConfig, n_train: int, n_val: int,
                   n_test_a: int, n_test_b: int, seed: int) -> dict:
    """Generate train/val/test_a/test_b splits plus summary stats.

    test_a holds out entity *names* (unseen entities, familiar phrasing) and
    test_b holds out the *template variant* (familiar entities, unseen phrasing) --
    kept separate so evaluation can tell the two generalization failures apart.
    """
    rng = random.Random(seed)
    shuffled_names = list(cfg.names)
    rng.shuffle(shuffled_names)
    n_heldout = max(3, int(len(shuffled_names) * cfg.heldout_name_frac))
    heldout_names, train_names = shuffled_names[:n_heldout], shuffled_names[n_heldout:]

    def sample_n(n: int, names: list[str], variant_map: dict) -> list[Example]:
        out = []
        for _ in range(n):
            tier = rng.choice([1, 2, 3])
            domain = rng.choice(cfg.domains)
            variant = variant_map[tier]
            out.append(_TIER_GENERATORS[tier](rng, cfg, domain, names, variant))
        return out

    train = sample_n(n_train, train_names, _TRAIN_VARIANT)
    val = sample_n(n_val, train_names, _TRAIN_VARIANT)
    test_a = sample_n(n_test_a, heldout_names, _TRAIN_VARIANT)
    test_b = sample_n(n_test_b, train_names, _HELDOUT_VARIANT)

    stats = {
        "language": cfg.lang_name,
        "seed": seed,
        "n_train": len(train),
        "n_val": len(val),
        "n_test_entity_generalization": len(test_a),
        "n_test_template_generalization": len(test_b),
        "n_train_names": len(train_names),
        "n_heldout_names": len(heldout_names),
        "domains": [d.key for d in cfg.domains],
        "tier_train_variant": _TRAIN_VARIANT,
        "tier_heldout_variant": _HELDOUT_VARIANT,
        "equal_trap_prob": cfg.equal_trap_prob,
    }
    return {"train": train, "val": val, "test_a": test_a, "test_b": test_b, "stats": stats}


def write_dataset(dataset: dict, out_dir: str) -> None:
    """Write the four splits as JSONL plus a stats.json, creating out_dir if needed."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test_a", "test_b"):
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for ex in dataset[split]:
                f.write(json.dumps(ex.as_record(), ensure_ascii=False) + "\n")
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(dataset["stats"], f, ensure_ascii=False, indent=2)
