# Architecture

## Data flow

```mermaid
flowchart LR
    A[SEC EDGAR] --> B["data.edgar\n(ticker->CIK, filings, caching)"]
    B --> C["text.sections\n(HTML -> Item 1A / Item 7 text)"]
    C --> D["text.preprocessing\n(sentence tokenization)"]
    D --> E["sentiment.*\n(lexicon / TF-IDF+LogReg / FinBERT)"]
    E --> F["analysis.tone_trend\n(per-filing net sentiment score)"]
    F --> G["pipeline / dashboard"]
    H[Financial PhraseBank] --> I["evaluation.phrasebank\n(accuracy / F1 / confusion matrix per tier)"]
    E -.shared interface.-> I
```

Every sentiment tier implements the same `BaseSentimentModel.predict(texts) -> label indices` interface, so the evaluation harness, the tone-trend analysis, and the dashboard all work identically regardless of which tier is plugged in.

## Module responsibilities

| Module | Responsibility | Key invariant |
|---|---|---|
| `data.edgar` | Ticker->CIK resolution, filing history, document download | Rate-limited, cached, requires real `User-Agent` identification per SEC policy |
| `text.sections` | Extract Item 1A / Item 7 from raw filing HTML | Last-occurrence heuristic to skip table-of-contents matches |
| `text.preprocessing` | Sentence tokenization | Protects abbreviations ("U.S.", "Inc.") and numeric decimals from false sentence breaks |
| `sentiment.base` | Common interface for all sentiment tiers | Canonical label order: `(negative, neutral, positive)` |
| `sentiment.lexicon` | Rule-based finance word-list scorer | Zero training, zero network - the mandatory naive baseline |
| `sentiment.tfidf_logreg` | Classical ML: TF-IDF + Logistic Regression | Must be `fit()` on labeled data before use |
| `sentiment.finbert` | Transformer wrapper (`ProsusAI/finbert`) | Reads label order from the model's own config - never hardcoded |
| `evaluation.phrasebank` | Benchmarks all three tiers on Financial PhraseBank | Downloads the original release zip directly - see note below |
| `analysis.tone_trend` | Multi-year sentiment trend per company | One row per (filing, item) |
| `pipeline` | End-to-end orchestration; CLI entry point | — |
| `dashboard.app` | Streamlit UI over `pipeline` and `evaluation` results | — |

## Key design decisions

- **Three sentiment tiers, one benchmark.** A lexicon, a classical ML model, and a transformer are all evaluated on the identical Financial PhraseBank test split. A single model's accuracy number means little without something to compare it to — this mirrors [alpha-research-lab](https://github.com/sfondrinimaria02-del/alpha-research-lab)'s "mandatory baseline" principle applied to NLP.
- **Never hardcode a third-party label order.** `FinBertSentimentModel` reads `model.config.id2label` and `load_phrasebank` looks labels up by name rather than position, remapping onto this project's canonical label order at runtime instead of assuming it matches. This isn't hypothetical caution: `ProsusAI/finbert`'s actual `id2label` is `{0: positive, 1: negative, 2: neutral}` - neither alphabetical nor matching this project's `(negative, neutral, positive)` convention. A hardcoded guess here would have silently swapped every positive and negative prediction.
- **Title-confirmed, last-occurrence heuristic for section extraction.** 10-K item headers are ambiguous three ways: the table of contents mentions each one, inline cross-references repeat the number mid-paragraph ("as discussed in Item 1A above"), and - discovered only by testing against Microsoft's real 10-K, not anticipated up front - many filers print the bare item number as a running page header on *every page* of that item's own section. Real accession data showed Microsoft's Item 1A/7 headers repeating 15+ times each; naively taking the last occurrence landed on the last page of content, not the header, undercounting Item 1A to 14-34 sentences instead of the real ~380-400. The fix requires a candidate to be both line-anchored (excludes cross-references) *and* immediately followed by the item's title (excludes running headers, which lack it) before the last remaining candidate is taken as real (excludes the table of contents, which always comes first). Title matching strips all non-letters rather than just collapsing whitespace, because at least one filing splits a title word itself across a spurious linebreak ("RISK" -> "RIS\nK"). Still a best-effort heuristic, not a claim of perfect extraction - robust SEC filing parsing is a genuinely hard, well-known problem even for commercial vendors.
- **A hand-rolled sentence tokenizer, not `nltk`.** Avoids a separate corpus-download step (`nltk.download('punkt')`) that would otherwise be needed just to import the package, at the cost of only handling the abbreviation patterns this module explicitly protects.
- **SEC API citizenship is enforced in code, not just documented.** `EdgarClient` refuses to run with a placeholder `User-Agent` and rate-limits every request - this is validation at a real external-system boundary, not decoration. It's also load-bearing in an unexpected way: SEC's edge/WAF returns a 403 for `User-Agent` strings containing `github.com`/`noreply` regardless of anything else in the string (bisected empirically while building this) - likely a bot-signature heuristic against CI/dev-tool traffic. Point `edgar.user_agent` at a real, non-GitHub contact.
- **Financial PhraseBank is downloaded directly from the original author's HF repo, not via `datasets.load_dataset`.** That dataset ships as a legacy loading script, a format the `datasets` library has since dropped support for entirely ("Dataset scripts are no longer supported"). Rather than depend on a third-party mirror of unknown fidelity, `evaluation.phrasebank` fetches the original 2014 release zip and parses its `<sentence>@<label>` format directly - one fewer heavy dependency (`datasets`) too.
- **No API key required for the core pipeline.** LLM-based extraction (e.g. via the Anthropic API) is deliberately kept out of the v1 critical path so anyone can clone this repo and run the full pipeline with zero paid dependencies; see the Roadmap.

## Repository layout

```
financial-nlp-lab/
├── configs/default.yaml       # experiment configuration
├── src/fin_nlp_lab/
│   ├── data/                  # SEC EDGAR client + caching
│   ├── text/                  # section extraction + sentence tokenization
│   ├── sentiment/              # lexicon, TF-IDF+LogReg, FinBERT - one shared interface
│   ├── evaluation/            # Financial PhraseBank benchmark harness
│   ├── analysis/              # multi-year tone-trend analysis
│   └── pipeline.py            # end-to-end orchestration + CLI
├── dashboard/app.py           # Streamlit UI
├── tests/                     # pytest suite
└── docs/                      # this file
```

## Roadmap (Phase 2)

- **Returns correlation**: join `analysis.tone_trend` output against subsequent stock returns (natural crossover with alpha-research-lab's walk-forward backtester) to test whether tone shifts actually predict anything.
- **LLM-based structured extraction**: an optional, pluggable path using an API model (e.g. Claude) for risk-factor categorization and forward-looking-statement flagging, with its own evaluation harness - kept out of the core pipeline so the project stays free and API-key-free by default.
- **Financial news sentiment** as a second text source alongside 10-Ks.

## Disclaimer

This project is for research and educational purposes only. Nothing here is investment advice, and no result in this repository should be construed as a recommendation to trade any security.
