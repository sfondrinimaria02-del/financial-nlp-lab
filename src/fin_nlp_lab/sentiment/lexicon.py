"""A finance-domain sentiment lexicon in the Loughran-McDonald methodology style.

This is a curated word list covering the same category methodology as the
well-known Loughran & McDonald (2011) financial dictionary (positive /
negative terms specific to financial disclosure language, as opposed to a
general-purpose sentiment lexicon like a movie-review wordlist) - it is a
curated subset, not a reproduction of their proprietary master dictionary.
"""

from __future__ import annotations

import re

import numpy as np

from fin_nlp_lab.sentiment.base import BaseSentimentModel

NEGATIVE_WORDS = frozenset(
    {
        "adverse", "adversely", "allegations", "alleging", "bankruptcy", "breach",
        "cautionary", "claims", "closure", "closures", "decline", "declined",
        "declines", "declining", "default", "defaults", "deficiency", "deficit",
        "delay", "delayed", "deteriorate", "deteriorated", "deterioration",
        "difficult", "difficulties", "difficulty", "disruption", "disruptions",
        "downturn", "failure", "failures", "fine", "fines", "fraud", "impairment",
        "impairments", "inability", "inadequate", "investigation",
        "investigations", "lawsuit", "lawsuits", "layoff", "layoffs", "liability",
        "litigation", "loss", "losses", "negative", "negatively", "penalty",
        "penalties", "recession", "restructuring", "shortfall", "shutdown",
        "slowdown", "suspend", "suspended", "termination", "terminated",
        "unable", "unfavorable", "violation", "violations", "volatile",
        "volatility", "weak", "weakness", "weakening", "writedown", "writeoff",
    }
)

POSITIVE_WORDS = frozenset(
    {
        "achieve", "achieved", "advantage", "beneficial", "benefit", "benefits",
        "boost", "boosted", "growth", "grew", "exceed", "exceeded", "exceeding",
        "excellent", "favorable", "favorably", "gain", "gains", "improve",
        "improved", "improvement", "improvements", "improving", "increase",
        "increased", "increases", "increasing", "innovation", "innovative",
        "leadership", "opportunities", "opportunity", "outperform",
        "outperformed", "positive", "positively", "profit", "profitability",
        "profitable", "progress", "record", "recovery", "robust", "solid",
        "strength", "strong", "stronger", "strongest", "succeed", "succeeded",
        "success", "successful", "successfully", "surpass", "surpassed",
        "sustain", "sustained", "upturn",
    }
)

_WORD_RE = re.compile(r"[a-zA-Z]+")


class LexiconSentimentModel(BaseSentimentModel):
    """Bag-of-words finance lexicon scorer - the mandatory naive baseline.

    Score = (positive hits - negative hits) / total words. Requires no
    training and no network access; every decision it makes is a word count
    you can verify by hand.
    """

    def __init__(self, neutral_band: float = 0.002):
        self.neutral_band = neutral_band

    def _score_one(self, text: str) -> float:
        words = _WORD_RE.findall(text.lower())
        if not words:
            return 0.0
        pos = sum(1 for w in words if w in POSITIVE_WORDS)
        neg = sum(1 for w in words if w in NEGATIVE_WORDS)
        return (pos - neg) / len(words)

    def predict(self, texts: list[str]) -> np.ndarray:
        scores = np.array([self._score_one(t) for t in texts])
        labels = np.full(len(texts), self.LABELS.index("neutral"))
        labels[scores > self.neutral_band] = self.LABELS.index("positive")
        labels[scores < -self.neutral_band] = self.LABELS.index("negative")
        return labels
