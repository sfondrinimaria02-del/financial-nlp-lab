"""Sentence tokenization tuned for financial filing text.

Naive `text.split(". ")` mangles financial text badly: abbreviations ("U.S.",
"Inc.", "No.") and numbers ("$1.5 million", "3.14%") all contain periods that
are not sentence boundaries. This splitter protects those cases before
splitting on real sentence-ending punctuation.
"""

from __future__ import annotations

import re

# Longer/more specific abbreviations must come before shorter ones they contain
# (e.g. "U.S.A" before "U.S"), or the shorter pattern would partially consume
# the longer one first and break the match.
_ABBREVIATIONS = [
    "U.S.A", "U.S", "U.K", "Inc", "Corp", "Ltd", "Co", "No", "vs", "etc",
    "e.g", "i.e", "Mr", "Mrs", "Ms", "Dr", "Jr", "Sr", "Fig", "St", "Rep",
]

_DOT_PLACEHOLDER = " DOT "
_NUMBER_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def split_sentences(text: str) -> list[str]:
    """Split `text` into sentences, protecting abbreviations and numeric decimals."""
    protected = _NUMBER_DOT_RE.sub(_DOT_PLACEHOLDER, text)
    for abbr in _ABBREVIATIONS:
        protected = re.sub(rf"\b{re.escape(abbr)}\.", abbr + _DOT_PLACEHOLDER, protected)

    sentences = []
    for raw in _SENTENCE_SPLIT_RE.split(protected):
        restored = raw.replace(_DOT_PLACEHOLDER, ".")
        cleaned = re.sub(r"\s+", " ", restored).strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences
