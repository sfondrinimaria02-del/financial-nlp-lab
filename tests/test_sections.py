import pytest

from fin_nlp_lab.text.sections import ITEM_TITLES, extract_item_section, html_to_text

SAMPLE_HTML = """
<html><body>
<h1>ACME CORP 10-K</h1>
<p>TABLE OF CONTENTS</p>
<p>Item 1A. Risk Factors ... 5</p>
<p>Item 1B. Unresolved Staff Comments ... 12</p>
<p>Item 7. Management's Discussion and Analysis ... 20</p>
<p>Item 7A. Quantitative and Qualitative Disclosures About Market Risk ... 30</p>
<hr/>
<p>PART I</p>
<p>Item 1A. Risk Factors</p>
<p>Our business is subject to a number of risks. Competition is intense.
Additional risk detail padding text goes here for length. As discussed
in Item 1A above, risks are material to our results.</p>
<p>Item 1B. Unresolved Staff Comments</p>
<p>None.</p>
<hr/>
<p>PART II</p>
<p>Item 7. Management's Discussion and Analysis</p>
<p>Revenue increased significantly this year. Further MD&amp;A detail
padding text goes here for length and realism.</p>
<p>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</p>
<p>We are exposed to interest rate risk.</p>
</body></html>
"""


def test_html_to_text_strips_tags_and_scripts():
    text = html_to_text(
        "<html><body><p>Hello</p><script>evil()</script><p>World</p></body></html>"
    )
    assert "Hello" in text
    assert "World" in text
    assert "evil" not in text


def test_extract_item_1a_skips_table_of_contents():
    text = html_to_text(SAMPLE_HTML)
    section = extract_item_section(text, "1A")
    assert section is not None
    assert "Competition is intense" in section
    assert "... 5" not in section  # the TOC line, not the real section


def test_extract_item_1a_ignores_inline_cross_reference_as_boundary():
    """A cross-reference back to 'Item 1A' inside the section body must not
    be mistaken for the next section's header and must not truncate the
    section early."""
    text = html_to_text(SAMPLE_HTML)
    section = extract_item_section(text, "1A")
    assert section is not None
    assert "As discussed" in section and "risks are material" in section


def test_extract_item_1a_stops_before_item_1b_real_section():
    text = html_to_text(SAMPLE_HTML)
    section = extract_item_section(text, "1A")
    assert section is not None
    assert "None." not in section  # that's Item 1B's body, not 1A's


def test_extract_item_7_gets_mda_not_toc():
    text = html_to_text(SAMPLE_HTML)
    section = extract_item_section(text, "7")
    assert section is not None
    assert "Revenue increased significantly" in section
    assert "... 20" not in section


def test_extract_skips_running_page_header_without_title():
    """Regression test: some real filers (e.g. Microsoft) print the bare item
    number as a running header on every page of that item's own section, with
    no title following. Taking the last bare "Item 7" would land on the last
    such running header instead of the real, titled section start."""
    html = """
    <html><body>
    <p>Item 7. Management's Discussion and Analysis ... 20</p>
    <p>Item 7</p>
    <p>ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION</p>
    <p>The real MD&amp;A content starts here with genuine analysis.</p>
    <p>Item 7</p>
    <p>More MD&amp;A content on page two of this section.</p>
    <p>Item 7</p>
    <p>Even more MD&amp;A content on page three, still no title nearby.</p>
    <p>Item 7A. Quantitative Disclosures</p>
    <p>Market risk discussion.</p>
    </body></html>
    """
    text = html_to_text(html)
    section = extract_item_section(text, "7")
    assert section is not None
    assert "The real MD&A content starts here" in section
    assert "page two" in section and "page three" in section  # not truncated early
    assert "Market risk discussion" not in section  # correctly bounded before 7A


def test_extract_handles_midword_linebreak_in_title():
    """Regression test: at least one real filing splits a title word across a
    spurious mid-word linebreak ("RISK" -> "RIS\\nK"); title confirmation must
    still recognize it rather than requiring an exact substring match."""
    html = """
    <html><body>
    <p>Item 1A. Risk Factors ... 5</p>
    <p>Item 1A</p>
    <p>ITEM 1A. RIS</p>
    <p>K FACTORS</p>
    <p>Our operations are subject to various risks and uncertainties.</p>
    <p>Item 1B</p>
    <p>Unresolved staff comments body.</p>
    </body></html>
    """
    text = html_to_text(html)
    section = extract_item_section(text, "1A")
    assert section is not None
    assert "Our operations are subject to various risks" in section


def test_extract_unsupported_item_raises():
    with pytest.raises(ValueError):
        extract_item_section("some text", "99")


def test_extract_missing_item_returns_none():
    text = html_to_text("<html><body><p>No items here at all.</p></body></html>")
    assert extract_item_section(text, "1A") is None


def test_item_titles_cover_supported_items():
    assert "1A" in ITEM_TITLES
    assert "7" in ITEM_TITLES
