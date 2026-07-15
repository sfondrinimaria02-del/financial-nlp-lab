"""End-to-end orchestration: EDGAR -> sections -> sentiment -> tone trend."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from fin_nlp_lab.analysis.tone_trend import build_tone_trend
from fin_nlp_lab.config import Config
from fin_nlp_lab.data.edgar import EdgarClient
from fin_nlp_lab.sentiment.finbert import FinBertSentimentModel

logger = logging.getLogger(__name__)


def run_pipeline(config: Config) -> dict[str, pd.DataFrame]:
    edgar = EdgarClient(
        user_agent=config.edgar.user_agent,
        cache_dir=config.edgar.cache_dir,
        requests_per_second=config.edgar.requests_per_second,
    )
    model = FinBertSentimentModel(
        model_name=config.sentiment.finbert.model_name,
        batch_size=config.sentiment.finbert.batch_size,
        max_length=config.sentiment.finbert.max_length,
    )

    results = {}
    for ticker in config.universe.tickers:
        logger.info("Building tone trend for %s", ticker)
        results[ticker] = build_tone_trend(
            ticker, edgar, model, config.sections.target_items, config.universe.years_back
        )
    return results


def _save_results(results: dict[str, pd.DataFrame], output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ticker, df in results.items():
        df.to_csv(out / f"{ticker}_tone_trend.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Financial NLP Lab pipeline end-to-end.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = Config.from_yaml(args.config)
    results = run_pipeline(config)
    _save_results(results, config.output.results_dir)

    for ticker, df in results.items():
        logger.info("%s: %d (filing, item) rows written", ticker, len(df))


if __name__ == "__main__":
    main()
