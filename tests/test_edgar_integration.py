"""Integration tests against the real SEC EDGAR API - excluded from default run."""

import pytest

from fin_nlp_lab.data.edgar import EdgarClient
from fin_nlp_lab.text.sections import extract_item_section, html_to_text

pytestmark = pytest.mark.integration


# SEC's edge/WAF appears to block User-Agent strings containing "github.com"
# or "noreply" (likely a bot-signature heuristic against CI/dev-tool traffic),
# independent of everything else in the string - verified empirically by
# bisecting a 403 down to that substring. Use a plain non-GitHub placeholder
# here instead.
USER_AGENT = "Financial NLP Lab Test Suite test-runner@financial-nlp-lab.invalid"


def test_resolve_cik_for_known_ticker(tmp_path):
    client = EdgarClient(user_agent=USER_AGENT, cache_dir=str(tmp_path))
    assert client.resolve_cik("AAPL") == 320193  # Apple Inc.'s well-known CIK


def test_list_filings_returns_recent_10ks(tmp_path):
    client = EdgarClient(user_agent=USER_AGENT, cache_dir=str(tmp_path))
    filings = client.list_filings("AAPL", limit=3)
    assert len(filings) == 3
    assert all(f.form_type == "10-K" for f in filings)
    assert filings[0].filing_date >= filings[-1].filing_date  # most recent first


def test_fetch_and_extract_real_filing_section(tmp_path):
    client = EdgarClient(user_agent=USER_AGENT, cache_dir=str(tmp_path))
    filings = client.list_filings("AAPL", limit=1)
    text = html_to_text(client.fetch_filing_text(filings[0]))
    section = extract_item_section(text, "1A")
    assert section is not None
    assert len(section) > 500


def test_rejects_placeholder_user_agent(tmp_path):
    with pytest.raises(ValueError):
        EdgarClient(
            user_agent="Financial NLP Lab research-contact@example.com", cache_dir=str(tmp_path)
        )
