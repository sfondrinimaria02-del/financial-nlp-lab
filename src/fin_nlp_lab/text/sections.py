"""Extract named Item sections (e.g. Item 1A Risk Factors, Item 7 MD&A) from raw 10-K HTML.

10-K filings are not structured documents, and item headers are ambiguous in
three distinct ways:

1. The table of contents mentions every item once, near the top.
2. Inline cross-references ("as discussed in Item 1A above...") can repeat
   the item number mid-paragraph.
3. Many filers print the item number as a running page header on *every
   page* of that item's own section (e.g. Microsoft's 10-K repeats
   "Item 7" dozens of times throughout its multi-page MD&A) - so simply
   taking the last occurrence of "Item 7" lands on the last page of MD&A
   content, not its header.

This module resolves all three by requiring a header candidate to be both
line-anchored (excludes case 2) *and* immediately followed by the item's
full title (excludes case 3, since running headers repeat the bare item
number without the title) - then takes the last such candidate (excludes
case 1, the table of contents, which always comes first). Robust SEC filing
parsing is a genuinely hard, well-known problem; this is a best-effort
approach, not a claim of perfect extraction.
"""

from __future__ import annotations

import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

# Modern 10-Ks are inline-XBRL XHTML, which trips bs4's "this looks like XML"
# heuristic. Parsing as HTML is deliberate here (we only want plain text
# out), not an oversight, so this specific warning is suppressed rather than
# left to print on every filing.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Item titles, for both section-boundary lookups and human-readable display.
ITEM_TITLES: dict[str, str] = {
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "2": "Properties",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
}

# What item(s) could plausibly follow each item we care about, bounding its section.
_NEXT_ITEMS: dict[str, list[str]] = {
    "1A": ["1B", "2"],
    "7": ["7A", "8"],
}

# A distinctive, encoding-safe substring of each extractable item's title,
# used to confirm a header candidate is real rather than a running-header
# artifact. Spaceless and plain ASCII: real filings mangle apostrophes
# ("Management's" -> "Management\x92s") and sometimes even break a single
# word across a spurious mid-word linebreak ("RISK" -> "RIS\nK"), so title
# text is compared with every separator stripped rather than verbatim.
_HEADER_CONFIRMATION_TEXT: dict[str, str] = {
    "1A": "riskfactors",
    "7": "discussionandanalysis",
}


def html_to_text(raw_html: str) -> str:
    """Strip HTML/XBRL markup down to plain text, collapsing excess whitespace."""
    soup = BeautifulSoup(raw_html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _item_header_pattern(item: str) -> re.Pattern:
    # Anchored to the start of a line: real headers sit in their own
    # paragraph/tag in extracted text, while inline cross-references like
    # "as discussed in Item 1A above" appear mid-paragraph. Without this
    # anchor, a cross-reference that happens to sit after the real header
    # would win the "last occurrence" heuristic below and corrupt the match.
    return re.compile(rf"(?:^|\n)\s*item\s*{re.escape(item)}\b\.?", re.IGNORECASE)


def _normalize_letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def _real_header_start(text: str, item: str) -> int | None:
    """Find the real section header for `item`, the last occurrence whose
    header is immediately followed by the item's title (see module docstring).
    """
    confirmation = _HEADER_CONFIRMATION_TEXT[item]
    starts = [
        m.start()
        for m in _item_header_pattern(item).finditer(text)
        if confirmation in _normalize_letters(text[m.end() : m.end() + 300])
    ]
    return starts[-1] if starts else None


def _first_match_after(text: str, item: str, after: int) -> int | None:
    for m in _item_header_pattern(item).finditer(text, after + 1):
        return m.start()
    return None


def extract_item_section(text: str, item: str) -> str | None:
    """Return the body text of `item` (e.g. "1A", "7"), or None if not found.

    `item` must be a key of `_HEADER_CONFIRMATION_TEXT` above.
    """
    if item not in _HEADER_CONFIRMATION_TEXT:
        raise ValueError(
            f"Unsupported item {item!r}; supported: {sorted(_HEADER_CONFIRMATION_TEXT)}"
        )

    start = _real_header_start(text, item)
    if start is None:
        return None

    end_candidates = [
        pos
        for nxt in _NEXT_ITEMS[item]
        if (pos := _first_match_after(text, nxt, start)) is not None
    ]
    end = min(end_candidates) if end_candidates else len(text)

    section = text[start:end].strip()
    return section if len(section) > 50 else None  # guard against a bare header, no real body
