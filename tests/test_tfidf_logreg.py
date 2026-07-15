import pytest

from fin_nlp_lab.sentiment.tfidf_logreg import TfidfLogRegSentimentModel

TRAIN_TEXTS = [
    "Profits soared and revenue grew strongly this year.",
    "The company achieved record profit and excellent growth.",
    "Losses mounted amid litigation and impairment charges.",
    "The firm faces bankruptcy risk and significant losses.",
    "The filing was submitted on the standard quarterly schedule.",
    "The office is located in the same building as before.",
] * 5
TRAIN_LABELS = [2, 2, 0, 0, 1, 1] * 5


def test_predict_before_fit_raises():
    model = TfidfLogRegSentimentModel()
    with pytest.raises(RuntimeError):
        model.predict(["Some text."])


def test_fit_then_predict_returns_valid_labels():
    model = TfidfLogRegSentimentModel(max_features=200, ngram_range=(1, 1)).fit(
        TRAIN_TEXTS, TRAIN_LABELS
    )
    predictions = model.predict(["Profits and revenue grew strongly."])
    assert predictions.shape == (1,)
    assert predictions[0] in {0, 1, 2}


def test_fit_returns_self_for_chaining():
    model = TfidfLogRegSentimentModel(max_features=200)
    result = model.fit(TRAIN_TEXTS, TRAIN_LABELS)
    assert result is model
