"""TF-IDF + Logistic Regression sentiment model, trained on labeled data."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from fin_nlp_lab.sentiment.base import BaseSentimentModel


class TfidfLogRegSentimentModel(BaseSentimentModel):
    """A classical ML sentiment model: TF-IDF features + multinomial logistic regression.

    Must be fit on labeled data (e.g. Financial PhraseBank) before use.
    """

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: tuple[int, int] = (1, 2),
        random_state: int = 42,
    ):
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        self.model = LogisticRegression(max_iter=1000, random_state=random_state)
        self._fitted = False

    def fit(self, texts: list[str], labels: list[int]) -> TfidfLogRegSentimentModel:
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)
        self._fitted = True
        return self

    def predict(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(
                "Call fit() before predict() - this model needs labeled training data first."
            )
        return self.model.predict(self.vectorizer.transform(texts))
