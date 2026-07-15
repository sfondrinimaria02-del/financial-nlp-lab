from fin_nlp_lab.sentiment.base import BaseSentimentModel
from fin_nlp_lab.sentiment.lexicon import LexiconSentimentModel


def test_positive_text_scores_positive():
    model = LexiconSentimentModel()
    labels = model.predict_labels(["Revenue growth was strong and profit improved significantly."])
    assert labels == ["positive"]


def test_negative_text_scores_negative():
    model = LexiconSentimentModel()
    labels = model.predict_labels(
        ["The company faces litigation, impairment charges, and a significant loss."]
    )
    assert labels == ["negative"]


def test_neutral_text_with_no_charged_words_scores_neutral():
    model = LexiconSentimentModel()
    labels = model.predict_labels(
        ["The company is headquartered in Delaware and files reports quarterly."]
    )
    assert labels == ["neutral"]


def test_predict_returns_valid_label_indices():
    model = LexiconSentimentModel()
    predictions = model.predict(["Strong growth.", "Major losses.", "Filed on time."])
    assert set(predictions.tolist()) <= set(range(len(BaseSentimentModel.LABELS)))


def test_empty_text_scores_neutral():
    model = LexiconSentimentModel()
    assert model.predict_labels([""]) == ["neutral"]
