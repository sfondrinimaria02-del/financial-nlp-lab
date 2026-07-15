"""Typed configuration loaded from YAML experiment files."""

from __future__ import annotations

from dataclasses import dataclass

import yaml


@dataclass
class EdgarConfig:
    user_agent: str
    cache_dir: str
    requests_per_second: float
    form_type: str


@dataclass
class UniverseConfig:
    tickers: list[str]
    years_back: int


@dataclass
class SectionsConfig:
    target_items: list[str]


@dataclass
class TfidfLogRegConfig:
    max_features: int
    ngram_range: list[int]
    random_state: int


@dataclass
class FinBertConfig:
    model_name: str
    batch_size: int
    max_length: int


@dataclass
class SentimentConfig:
    tfidf_logreg: TfidfLogRegConfig
    finbert: FinBertConfig


@dataclass
class EvaluationConfig:
    dataset: str
    dataset_config: str
    test_size: float
    random_state: int


@dataclass
class OutputConfig:
    results_dir: str


@dataclass
class Config:
    edgar: EdgarConfig
    universe: UniverseConfig
    sections: SectionsConfig
    sentiment: SentimentConfig
    evaluation: EvaluationConfig
    output: OutputConfig

    @staticmethod
    def from_yaml(path: str) -> Config:
        with open(path) as f:
            raw = yaml.safe_load(f)
        return Config(
            edgar=EdgarConfig(**raw["edgar"]),
            universe=UniverseConfig(**raw["universe"]),
            sections=SectionsConfig(**raw["sections"]),
            sentiment=SentimentConfig(
                tfidf_logreg=TfidfLogRegConfig(**raw["sentiment"]["tfidf_logreg"]),
                finbert=FinBertConfig(**raw["sentiment"]["finbert"]),
            ),
            evaluation=EvaluationConfig(**raw["evaluation"]),
            output=OutputConfig(**raw["output"]),
        )
