"""FinBERT transformer sentiment model (ProsusAI/finbert by default)."""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fin_nlp_lab.sentiment.base import BaseSentimentModel


class FinBertSentimentModel(BaseSentimentModel):
    """Wraps a HuggingFace finance-tuned transformer behind the shared interface.

    Downloads model weights (~400MB) from HuggingFace Hub on first use - no
    API key required, but does require network access the first time.
    """

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        batch_size: int = 16,
        max_length: int = 256,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.batch_size = batch_size
        self.max_length = max_length
        self._label_remap = self._build_label_remap()

    def _build_label_remap(self) -> dict[int, int]:
        """Map the model's own id2label onto this project's LABELS index order.

        Never hardcode a guessed label order for a third-party model: read it
        from the model's own config, since label ordering is model-specific
        and getting it wrong silently produces confidently wrong predictions.
        """
        remap = {}
        for model_idx, name in self.model.config.id2label.items():
            normalized = name.strip().lower()
            if normalized not in self.LABELS:
                raise ValueError(
                    f"Unrecognized label {name!r} from model config; expected one of {self.LABELS}"
                )
            remap[int(model_idx)] = self.LABELS.index(normalized)
        return remap

    def predict(self, texts: list[str]) -> np.ndarray:
        all_indices: list[int] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self.model(**inputs).logits
            all_indices.extend(logits.argmax(dim=-1).tolist())
        return np.array([self._label_remap[i] for i in all_indices])
