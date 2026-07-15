"""Evaluate every sentiment tier against the Financial PhraseBank benchmark.

Financial PhraseBank (Malo et al., 2014) is ~4800 sentences from financial
news, each labeled negative/neutral/positive by finance professionals with
varying annotator-agreement thresholds. We use the "sentences_allagree"
subset (100% agreement) for the cleanest available ground truth.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from fin_nlp_lab.config import Config
from fin_nlp_lab.sentiment.base import BaseSentimentModel
from fin_nlp_lab.sentiment.finbert import FinBertSentimentModel
from fin_nlp_lab.sentiment.lexicon import LexiconSentimentModel
from fin_nlp_lab.sentiment.tfidf_logreg import TfidfLogRegSentimentModel

_PHRASEBANK_REPO = "takala/financial_phrasebank"
_PHRASEBANK_ZIP_PATH = "data/FinancialPhraseBank-v1.0.zip"
_AGREEMENT_FILES = {
    "sentences_50agree": "Sentences_50Agree.txt",
    "sentences_66agree": "Sentences_66Agree.txt",
    "sentences_75agree": "Sentences_75Agree.txt",
    "sentences_allagree": "Sentences_AllAgree.txt",
}


@dataclass(frozen=True)
class EvalResult:
    model_name: str
    accuracy: float
    macro_f1: float
    report: str
    confusion: np.ndarray


def load_phrasebank(dataset_config: str = "sentences_allagree") -> tuple[list[str], list[int]]:
    """Load Financial PhraseBank sentences straight from the original author's raw release.

    The HF `datasets` library dropped support for legacy script-based dataset
    loaders, and the "financial_phrasebank" dataset ships as exactly that -
    so this downloads the original release zip (Malo et al., 2014) directly
    from the author's HF repo and parses it, rather than going through
    `datasets.load_dataset`. Each line is "<sentence>@<label>"; label is one
    of negative/neutral/positive, matching BaseSentimentModel.LABELS already,
    but we still look it up by name rather than assume a fixed position.
    """
    if dataset_config not in _AGREEMENT_FILES:
        raise ValueError(
            f"Unknown PhraseBank config {dataset_config!r}; expected one of "
            f"{sorted(_AGREEMENT_FILES)}"
        )

    zip_path = hf_hub_download(_PHRASEBANK_REPO, _PHRASEBANK_ZIP_PATH, repo_type="dataset")
    filename = _AGREEMENT_FILES[dataset_config]
    with zipfile.ZipFile(zip_path) as zf:
        raw = zf.read(f"FinancialPhraseBank-v1.0/{filename}")

    texts: list[str] = []
    labels: list[int] = []
    for line in raw.decode("latin-1").splitlines():
        line = line.strip()
        if not line or "@" not in line:
            continue
        text, _, label = line.rpartition("@")
        label = label.strip().lower()
        if label not in BaseSentimentModel.LABELS:
            continue
        texts.append(text.strip())
        labels.append(BaseSentimentModel.LABELS.index(label))
    return texts, labels


def evaluate_model(
    model: BaseSentimentModel, texts: list[str], labels: list[int], model_name: str
) -> EvalResult:
    predictions = model.predict(texts)
    accuracy = float(np.mean(predictions == np.array(labels)))
    report_dict = classification_report(
        labels,
        predictions,
        labels=list(range(len(BaseSentimentModel.LABELS))),
        target_names=list(BaseSentimentModel.LABELS),
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        labels,
        predictions,
        labels=list(range(len(BaseSentimentModel.LABELS))),
        target_names=list(BaseSentimentModel.LABELS),
        zero_division=0,
    )
    confusion = confusion_matrix(
        labels, predictions, labels=list(range(len(BaseSentimentModel.LABELS)))
    )
    return EvalResult(
        model_name=model_name,
        accuracy=accuracy,
        macro_f1=float(report_dict["macro avg"]["f1-score"]),
        report=report_text,
        confusion=confusion,
    )


def run_full_benchmark(config: Config) -> dict[str, EvalResult]:
    """Train (where applicable) and evaluate all three sentiment tiers on the same split."""
    texts, labels = load_phrasebank(config.evaluation.dataset_config)
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=config.evaluation.test_size,
        random_state=config.evaluation.random_state,
        stratify=labels,
    )

    results = {}

    lexicon = LexiconSentimentModel()
    results["lexicon"] = evaluate_model(lexicon, test_texts, test_labels, "lexicon")

    tfidf = TfidfLogRegSentimentModel(
        max_features=config.sentiment.tfidf_logreg.max_features,
        ngram_range=tuple(config.sentiment.tfidf_logreg.ngram_range),
        random_state=config.sentiment.tfidf_logreg.random_state,
    ).fit(train_texts, train_labels)
    results["tfidf_logreg"] = evaluate_model(tfidf, test_texts, test_labels, "tfidf_logreg")

    finbert = FinBertSentimentModel(
        model_name=config.sentiment.finbert.model_name,
        batch_size=config.sentiment.finbert.batch_size,
        max_length=config.sentiment.finbert.max_length,
    )
    results["finbert"] = evaluate_model(finbert, test_texts, test_labels, "finbert")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark sentiment models against Financial PhraseBank."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    results = run_full_benchmark(config)

    out = Path(config.output.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        name: {"accuracy": r.accuracy, "macro_f1": r.macro_f1} for name, r in results.items()
    }
    (out / "phrasebank_benchmark.json").write_text(json.dumps(summary, indent=2))

    for name, r in results.items():
        print(f"\n=== {name} ===")
        print(f"Accuracy: {r.accuracy:.3f}  Macro F1: {r.macro_f1:.3f}")
        print(r.report)


if __name__ == "__main__":
    main()
