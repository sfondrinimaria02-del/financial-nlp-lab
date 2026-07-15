"""Streamlit dashboard for exploring Financial NLP Lab interactively."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fin_nlp_lab.analysis.tone_trend import score_filing_item
from fin_nlp_lab.config import Config
from fin_nlp_lab.data.edgar import EdgarClient
from fin_nlp_lab.evaluation.phrasebank import load_phrasebank, run_full_benchmark
from fin_nlp_lab.sentiment.base import BaseSentimentModel
from fin_nlp_lab.sentiment.finbert import FinBertSentimentModel
from fin_nlp_lab.sentiment.lexicon import LexiconSentimentModel
from fin_nlp_lab.sentiment.tfidf_logreg import TfidfLogRegSentimentModel
from fin_nlp_lab.text.preprocessing import split_sentences
from fin_nlp_lab.text.sections import ITEM_TITLES, extract_item_section, html_to_text

st.set_page_config(page_title="Financial NLP Lab", layout="wide")

CONFIG_PATH = "configs/default.yaml"


@st.cache_resource(show_spinner="Loading FinBERT...")
def _load_finbert(model_name: str, batch_size: int, max_length: int) -> FinBertSentimentModel:
    return FinBertSentimentModel(
        model_name=model_name, batch_size=batch_size, max_length=max_length
    )


@st.cache_resource(show_spinner="Training TF-IDF + Logistic Regression on Financial PhraseBank...")
def _load_tfidf_logreg(_config: Config) -> TfidfLogRegSentimentModel:
    texts, labels = load_phrasebank(_config.evaluation.dataset_config)
    return TfidfLogRegSentimentModel(
        max_features=_config.sentiment.tfidf_logreg.max_features,
        ngram_range=tuple(_config.sentiment.tfidf_logreg.ngram_range),
        random_state=_config.sentiment.tfidf_logreg.random_state,
    ).fit(texts, labels)


def _get_model(tier: str, config: Config) -> BaseSentimentModel:
    if tier == "lexicon":
        return LexiconSentimentModel()
    if tier == "tfidf_logreg":
        return _load_tfidf_logreg(config)
    if tier == "finbert":
        return _load_finbert(
            config.sentiment.finbert.model_name,
            config.sentiment.finbert.batch_size,
            config.sentiment.finbert.max_length,
        )
    raise ValueError(f"Unknown model tier: {tier!r}")


@st.cache_data(show_spinner="Fetching filings from SEC EDGAR...")
def _cached_filings(
    ticker: str, user_agent: str, cache_dir: str, requests_per_second: float, years_back: int
):
    edgar = EdgarClient(
        user_agent=user_agent, cache_dir=cache_dir, requests_per_second=requests_per_second
    )
    filings = edgar.list_filings(ticker, limit=years_back)
    texts = {f.accession_number: html_to_text(edgar.fetch_filing_text(f)) for f in filings}
    return filings, texts


@st.cache_data(show_spinner="Running PhraseBank benchmark (trains TF-IDF, loads FinBERT)...")
def _cached_benchmark(_config: Config):
    return run_full_benchmark(_config)


def main() -> None:
    st.title("Financial NLP Lab")
    st.caption(
        "Sentiment analysis on real SEC 10-K filings, benchmarked across a lexicon, "
        "classical ML, and a transformer model. Research & education only — not investment advice."
    )

    config = Config.from_yaml(CONFIG_PATH)

    with st.sidebar:
        st.header("Settings")
        ticker = st.text_input("Ticker", value=config.universe.tickers[0]).strip().upper()
        model_tier = st.selectbox(
            "Sentiment model", ["lexicon", "tfidf_logreg", "finbert"], index=0
        )
        years_back = st.slider("Filings to fetch", 1, 10, min(5, config.universe.years_back))
        item = st.selectbox(
            "Section",
            config.sections.target_items,
            format_func=lambda i: f"Item {i} - {ITEM_TITLES.get(i, '')}",
        )
        run_clicked = st.button("Fetch & analyze", type="primary")

    tab_trend, tab_explorer, tab_benchmark = st.tabs(
        ["Tone Trend", "Filing Explorer", "Model Benchmark"]
    )

    if run_clicked:
        try:
            filings, texts = _cached_filings(
                ticker,
                config.edgar.user_agent,
                config.edgar.cache_dir,
                config.edgar.requests_per_second,
                years_back,
            )
        except Exception as exc:  # network/data issues from the external SEC API
            st.error(f"Failed to fetch filings for {ticker}: {exc}")
            return
        st.session_state["last_run"] = (ticker, model_tier, item, filings, texts)

    if "last_run" not in st.session_state:
        with tab_trend:
            st.info("Set a ticker in the sidebar and click **Fetch & analyze** to begin.")
    else:
        run_ticker, run_tier, run_item, filings, texts = st.session_state["last_run"]
        model = _get_model(run_tier, config)

        rows = []
        for filing in filings:
            section = extract_item_section(texts[filing.accession_number], run_item)
            if section is None:
                continue
            n_sentences, score = score_filing_item(model, section)
            rows.append(
                {
                    "filing_date": filing.filing_date,
                    "n_sentences": n_sentences,
                    "mean_score": score,
                    "section": section,
                }
            )
        trend_df = pd.DataFrame(rows).sort_values("filing_date")

        with tab_trend:
            _render_trend(run_ticker, run_item, trend_df)
        with tab_explorer:
            _render_explorer(model, trend_df)

    with tab_benchmark:
        _render_benchmark(config)


def _render_trend(ticker: str, item: str, trend_df: pd.DataFrame) -> None:
    if trend_df.empty:
        st.warning(
            f"No Item {item} sections could be extracted for {ticker} in the fetched filings."
        )
        return

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=trend_df["filing_date"], y=trend_df["mean_score"], mode="lines+markers")
    )
    fig.update_layout(
        title=f"{ticker} - Item {item} ({ITEM_TITLES.get(item, '')}) tone over time",
        xaxis_title="Filing date",
        yaxis_title="Net sentiment (positive frac. - negative frac.)",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(trend_df[["filing_date", "n_sentences", "mean_score"]], use_container_width=True)


def _render_explorer(model: BaseSentimentModel, trend_df: pd.DataFrame) -> None:
    if trend_df.empty:
        st.info("No filings to explore.")
        return
    filing_date = st.selectbox("Filing", trend_df["filing_date"].tolist())
    section = trend_df.loc[trend_df["filing_date"] == filing_date, "section"].iloc[0]
    sentences = split_sentences(section)
    predictions = model.predict_labels(sentences) if sentences else []

    colors = {"positive": "#1a7f37", "negative": "#cf222e", "neutral": "#57606a"}
    html_parts = [
        f'<span style="color:{colors[label]}" title="{label}">{html.escape(sentence)}</span>'
        for sentence, label in zip(sentences, predictions, strict=True)
    ]
    st.markdown(" ".join(html_parts), unsafe_allow_html=True)


def _render_benchmark(config: Config) -> None:
    st.subheader("Financial PhraseBank benchmark")
    st.caption("Same held-out test split, same metrics, for all three tiers - no cherry-picking.")
    if st.button("Run benchmark"):
        results = _cached_benchmark(config)
        summary = pd.DataFrame(
            {name: {"accuracy": r.accuracy, "macro_f1": r.macro_f1} for name, r in results.items()}
        ).T
        st.dataframe(summary.style.format("{:.3f}"), use_container_width=True)
        for name, r in results.items():
            with st.expander(f"{name} - classification report"):
                st.text(r.report)


if __name__ == "__main__":
    main()
