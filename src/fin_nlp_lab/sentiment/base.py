"""Common interface shared by every sentiment scoring tier."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseSentimentModel(ABC):
    """Scores text as negative / neutral / positive sentiment."""

    LABELS: tuple[str, ...] = ("negative", "neutral", "positive")

    @abstractmethod
    def predict(self, texts: list[str]) -> np.ndarray:
        """Return an array of label indices into `LABELS`, one per input text."""

    def predict_labels(self, texts: list[str]) -> list[str]:
        return [self.LABELS[i] for i in self.predict(texts)]
