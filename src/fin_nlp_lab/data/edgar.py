"""SEC EDGAR client: ticker->CIK resolution, filing history, and document download.

SEC requires a descriptive User-Agent identifying the requester for all
programmatic access (https://www.sec.gov/os/webmaster-faq#developers) and
asks that automated tools stay under ~10 requests/second. Both are enforced
here rather than left to the caller.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import requests

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/{document}"


@dataclass(frozen=True)
class FilingMeta:
    ticker: str
    cik: int
    accession_number: str
    form_type: str
    filing_date: str
    primary_document: str

    @property
    def document_url(self) -> str:
        accession_nodash = self.accession_number.replace("-", "")
        return ARCHIVES_URL.format(
            cik=self.cik, accession_nodash=accession_nodash, document=self.primary_document
        )


class EdgarClient:
    """Thin, rate-limited, caching client over the public SEC EDGAR APIs.

    Note: SEC's submissions API only returns each filer's *recent* filings
    (older filings are paginated separately and not fetched here) - this
    comfortably covers years_back for normal-frequency filers like the
    ones in the default config, but very long histories may need pagination
    this client doesn't implement.
    """

    def __init__(
        self,
        user_agent: str,
        cache_dir: str | Path = ".cache/edgar",
        requests_per_second: float = 5.0,
    ):
        if "example.com" in user_agent or "@" not in user_agent:
            raise ValueError(
                "Set edgar.user_agent in your config to your own 'Name contact-email' "
                "before making real requests - SEC requires genuine requester "
                "identification for programmatic access."
            )
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent})
        self._min_interval = 1.0 / requests_per_second
        self._last_request_time = 0.0
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get(self, url: str) -> requests.Response:
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        response = self._session.get(url, timeout=30)
        self._last_request_time = time.monotonic()
        response.raise_for_status()
        return response

    def resolve_cik(self, ticker: str) -> int:
        """Look up a ticker's CIK via SEC's published ticker->CIK mapping (cached locally)."""
        cache_path = self.cache_dir / "company_tickers.json"
        if cache_path.exists():
            mapping = json.loads(cache_path.read_text())
        else:
            mapping = self._get(TICKERS_URL).json()
            cache_path.write_text(json.dumps(mapping))

        ticker_upper = ticker.upper()
        for entry in mapping.values():
            if entry["ticker"].upper() == ticker_upper:
                return int(entry["cik_str"])
        raise ValueError(f"No CIK found for ticker {ticker!r}")

    def list_filings(
        self, ticker: str, form_type: str = "10-K", limit: int | None = None
    ) -> list[FilingMeta]:
        """List a company's filings of the given form type, most recent first."""
        cik = self.resolve_cik(ticker)
        cache_path = self.cache_dir / f"submissions_{cik}.json"
        if cache_path.exists():
            submissions = json.loads(cache_path.read_text())
        else:
            submissions = self._get(SUBMISSIONS_URL.format(cik=cik)).json()
            cache_path.write_text(json.dumps(submissions))

        recent = submissions["filings"]["recent"]
        filings = [
            FilingMeta(
                ticker=ticker.upper(),
                cik=cik,
                accession_number=recent["accessionNumber"][i],
                form_type=form,
                filing_date=recent["filingDate"][i],
                primary_document=recent["primaryDocument"][i],
            )
            for i, form in enumerate(recent["form"])
            if form == form_type
        ]
        filings.sort(key=lambda f: f.filing_date, reverse=True)
        return filings[:limit] if limit else filings

    def fetch_filing_text(self, filing: FilingMeta) -> str:
        """Download (and cache) the raw HTML/text of a filing's primary document."""
        cache_path = self.cache_dir / f"{filing.accession_number}.html"
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8", errors="replace")
        text = self._get(filing.document_url).text
        cache_path.write_text(text, encoding="utf-8")
        return text
