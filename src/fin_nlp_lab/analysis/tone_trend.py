"""Track how a company's Risk Factors / MD&A tone shifts across consecutive 10-Ks."""

from __future__ import annotations

import pandas as pd

from fin_nlp_lab.data.edgar import EdgarClient
from fin_nlp_lab.sentiment.base import BaseSentimentModel
from fin_nlp_lab.text.preprocessing import split_sentences
from fin_nlp_lab.text.sections import extract_item_section, html_to_text


def score_filing_item(model: BaseSentimentModel, text: str) -> tuple[int, float]:
    """Return (n_sentences, net_score) where net_score = frac(positive) - frac(negative)."""
    sentences = split_sentences(text)
    if not sentences:
        return 0, float("nan")
    predictions = model.predict(sentences)
    positive = float((predictions == BaseSentimentModel.LABELS.index("positive")).mean())
    negative = float((predictions == BaseSentimentModel.LABELS.index("negative")).mean())
    return len(sentences), positive - negative


def build_tone_trend(
    ticker: str,
    edgar: EdgarClient,
    model: BaseSentimentModel,
    items: list[str],
    years_back: int,
) -> pd.DataFrame:
    """Return one row per (filing, item) with a net sentiment score in [-1, 1]."""
    filings = edgar.list_filings(ticker, limit=years_back)
    rows = []
    for filing in filings:
        text = html_to_text(edgar.fetch_filing_text(filing))
        for item in items:
            section = extract_item_section(text, item)
            if section is None:
                continue
            n_sentences, score = score_filing_item(model, section)
            rows.append(
                {
                    "ticker": ticker,
                    "filing_date": filing.filing_date,
                    "item": item,
                    "n_sentences": n_sentences,
                    "mean_score": score,
                }
            )
    return pd.DataFrame(rows).sort_values(["item", "filing_date"]).reset_index(drop=True)
