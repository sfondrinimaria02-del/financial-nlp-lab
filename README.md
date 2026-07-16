# Financial NLP Lab

![CI](https://github.com/sfondrinimaria02-del/financial-nlp-lab/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

NLP sentiment analysis on real SEC 10-K filings, with three modeling tiers benchmarked against each other on the same held-out academic dataset — not a single model presented in isolation.

## Why this project exists

A sentiment score is only as credible as the evaluation behind it. Financial NLP Lab pulls real 10-K filings straight from SEC EDGAR, extracts the sections analysts actually read (Risk Factors, MD&A), and scores them with three deliberately different techniques:

- **A finance lexicon** (Loughran-McDonald-style word lists) — transparent, zero training, the mandatory "does anything fancier actually beat a word count?" baseline.
- **TF-IDF + Logistic Regression**, trained on the Financial PhraseBank — a real, engineered classical ML model.
- **FinBERT**, a transformer pretrained on financial text — the deep-learning tier.

All three are evaluated on the same **Financial PhraseBank** benchmark (finance-professional-labeled sentences), so the comparison table is honest rather than cherry-picked. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full data flow and design rationale.

## Features

- SEC EDGAR client with proper `User-Agent` identification and rate limiting (per SEC's fair-access policy) and local caching
- 10-K section extraction (Item 1A Risk Factors, Item 7 MD&A) from real, messy filing HTML
- Financial-text-aware sentence tokenizer (handles "U.S.", "Inc.", "$1.5 million", etc. without mangling sentence boundaries)
- Three sentiment tiers sharing one interface, all benchmarked on Financial PhraseBank: accuracy, precision, recall, F1, confusion matrix
- Multi-year tone-trend analysis: track how a company's Risk Factors / MD&A sentiment shifts filing to filing
- Interactive Streamlit dashboard: browse filings, see sentiment-highlighted text, tone trend charts, and the model benchmark table
- Config-driven experiments, full pytest suite (unit vs. integration split), ruff linting, GitHub Actions CI

## Installation

```bash
git clone https://github.com/sfondrinimaria02-del/financial-nlp-lab.git
cd financial-nlp-lab
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash); use .venv\Scripts\activate.bat for cmd.exe
# source .venv/bin/activate        # macOS/Linux
pip install -e ".[dev]"
```

`torch` + `transformers` make this a heavier install than a typical pure-tabular project (a few hundred MB) and FinBERT's weights (~400MB) download on first use — that's expected for a transformer-backed NLP pipeline, not a bug.

Before running against the real SEC API, edit `configs/default.yaml` and set `edgar.user_agent` to your own `"Name contact-email"` — SEC requires real requester identification for programmatic access.

## Usage

### Run the research pipeline

```bash
python -m fin_nlp_lab.pipeline --config configs/default.yaml
# or, after installation:
fin-nlp-lab --config configs/default.yaml
```

Downloads recent 10-Ks for the configured tickers, extracts sections, scores sentiment with all three tiers, and writes tone-trend results to `results/`.

### Launch the interactive dashboard

```bash
streamlit run dashboard/app.py
```

### Run the evaluation benchmark

```bash
python -m fin_nlp_lab.evaluation.phrasebank --config configs/default.yaml
```

## Results

### PhraseBank benchmark

All three tiers, same held-out test split (30% of `sentences_allagree`, 680 sentences):

| Model | Accuracy | Macro F1 |
|-------|---------:|---------:|
| Lexicon (rule-based) | 73.4% | 0.548 |
| TF-IDF + Logistic Regression | 85.1% | 0.779 |
| FinBERT (transformer) | 96.8% | 0.959 |

Each tier earns its added complexity: the lexicon struggles most on the negative class (recall 0.14 — most negative sentences don't contain an obviously "negative" word), TF-IDF+LogReg roughly halves the error rate, and FinBERT nearly closes the gap to a perfect score. This progression, not any single number, is the actual result.

### Tone trend (AAPL & MSFT, 3 most recent 10-Ks, FinBERT)

| Ticker | Filing date | Item 1A (Risk Factors) | Item 7 (MD&A) |
|--------|------------|------------------------:|---------------:|
| AAPL | 2023-11-03 | -0.390 | -0.169 |
| AAPL | 2024-11-01 | -0.385 | +0.042 |
| AAPL | 2025-10-31 | -0.405 | -0.013 |
| MSFT | 2023-07-27 | -0.392 | +0.025 |
| MSFT | 2024-07-30 | -0.405 | +0.094 |
| MSFT | 2025-07-30 | -0.399 | +0.079 |

Scores are (fraction positive − fraction negative) over each section's sentences. Risk Factors sections score consistently negative for both companies across every year — exactly what should happen, since that section's entire purpose is enumerating risks — while MD&A tone is milder and more mixed, tracking each company's actual year-to-year narrative. That consistency is itself a sanity check on the pipeline, not just a result.

**A real bug this surfaced:** the first version of the section-extraction heuristic (see `docs/ARCHITECTURE.md`) undercounted Microsoft's Item 1A at 14-34 sentences instead of the ~380-400 above, because Microsoft's 10-K repeats "Item 7"/"Item 1A" as a running page header throughout each section — "take the last occurrence" landed on the last page of content instead of the real header. Fixed by requiring the header to be immediately followed by its title before it counts as a candidate.

![FinBERT tone trend, AAPL vs. MSFT](docs/img/tone_trend.png)

## Screenshots

The chart above is real pipeline output. The dashboard (`streamlit run dashboard/app.py`) is interactive — browse filings, see sentiment-highlighted text inline, and view the tone-trend chart and model benchmark table from a live run.

## Project structure

```
financial-nlp-lab/
├── configs/default.yaml       # experiment configuration
├── src/fin_nlp_lab/
│   ├── data/                  # SEC EDGAR client + caching
│   ├── text/                  # section extraction + sentence tokenization
│   ├── sentiment/             # lexicon, TF-IDF+LogReg, FinBERT - one shared interface
│   ├── evaluation/            # Financial PhraseBank benchmark harness
│   ├── analysis/              # multi-year tone-trend analysis
│   └── pipeline.py            # end-to-end orchestration + CLI
├── dashboard/app.py           # Streamlit UI
├── tests/                     # pytest suite
└── docs/                      # architecture doc
```

## Testing

```bash
pytest --cov=fin_nlp_lab   # unit tests: section extraction, tokenization, lexicon, TF-IDF
ruff check .
```

Network- and model-weight-dependent tests (EDGAR, PhraseBank download, FinBERT) are excluded from the default run and live behind an `integration` marker so CI stays fast and isn't at the mercy of third-party services:

```bash
pytest -m integration
```

## Roadmap

- Correlate tone-trend shifts with subsequent stock returns (natural crossover with [alpha-research-lab](https://github.com/sfondrinimaria02-del/alpha-research-lab)'s walk-forward backtester)
- Optional LLM-based structured extraction (risk categorization, forward-looking-statement flagging) via an API model, kept out of the core pipeline so the project stays fully reproducible with no API key required
- Financial news sentiment as a second text source alongside 10-Ks

## Disclaimer

This project is for research and educational purposes only. Nothing in this repository is investment advice, and no result here should be construed as a recommendation to trade any security.

## License

[MIT](LICENSE)
