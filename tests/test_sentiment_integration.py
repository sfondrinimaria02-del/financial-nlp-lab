"""Integration tests that download real model weights / datasets - excluded from default run."""

import pytest

from fin_nlp_lab.config import Config
from fin_nlp_lab.evaluation.phrasebank import load_phrasebank, run_full_benchmark
from fin_nlp_lab.sentiment.finbert import FinBertSentimentModel

pytestmark = pytest.mark.integration


def test_load_phrasebank_returns_labeled_sentences():
    texts, labels = load_phrasebank()
    assert len(texts) > 1000
    assert len(texts) == len(labels)
    assert set(labels) <= {0, 1, 2}


def test_finbert_loads_and_predicts_real_examples():
    model = FinBertSentimentModel()
    labels = model.predict_labels(
        [
            "The company reported record profits and strong growth.",
            "The company filed for bankruptcy amid mounting losses.",
        ]
    )
    assert labels[0] == "positive"
    assert labels[1] == "negative"


def test_full_benchmark_runs_all_three_tiers(tmp_path):
    config = Config.from_yaml("configs/default.yaml")
    config.output.results_dir = str(tmp_path)
    results = run_full_benchmark(config)
    assert set(results) == {"lexicon", "tfidf_logreg", "finbert"}
    for result in results.values():
        assert 0.0 <= result.accuracy <= 1.0
        assert 0.0 <= result.macro_f1 <= 1.0
