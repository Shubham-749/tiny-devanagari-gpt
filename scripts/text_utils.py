"""Shared text-cleaning utilities used by both the Hindi and Nepali data pipelines.

Kept here (outside hindi/ and nepali/) because it is generic string-processing
code with no language-specific vocabulary, tokenizer, or model logic -- reusing
it does not violate the "no shared artifacts between Model H and Model L" rule,
which is about data/tokenizer/weights, not about plumbing code.
"""
import hashlib
import re
import unicodedata

DEVANAGARI_RANGE = (0x0900, 0x097F)

_WS_RE = re.compile(r"[ \t ]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([।,.:;!?)])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(])\s+")


def normalize_unicode(text: str) -> str:
    """Apply NFC normalization and collapse messy whitespace from HTML scraping.

    Devanagari text scraped from sites that wrap numbers/inline tags in
    separate DOM nodes often ends up with spurious spaces before punctuation
    (e.g. "भारत ." instead of "भारत."); this also cleans that up.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("​", "").replace("﻿", "")
    text = _WS_RE.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN_RE.sub(r"\1", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def devanagari_ratio(text: str) -> float:
    """Return the fraction of alphabetic characters in `text` that are Devanagari.

    Used to filter out pages that are in the wrong language/script (e.g. an
    English press release sharing the same ID space as Hindi ones).
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    lo, hi = DEVANAGARI_RANGE
    devanagari = sum(1 for c in letters if lo <= ord(c) <= hi)
    return devanagari / len(letters)


def is_mostly_devanagari(text: str, threshold: float = 0.6) -> bool:
    """True if at least `threshold` fraction of the text's letters are Devanagari."""
    return devanagari_ratio(text) >= threshold


def content_hash(text: str) -> str:
    """Stable hash of normalized text, used for exact-duplicate detection."""
    normalized = normalize_unicode(text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def word_char_stats(text: str) -> dict:
    """Return basic size stats (chars, words, paragraphs) for corpus reporting."""
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    return {
        "chars": len(text),
        "words": len(text.split()),
        "paragraphs": len(paragraphs),
    }
