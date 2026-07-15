from fin_nlp_lab.text.preprocessing import split_sentences


def test_splits_on_simple_sentence_boundary():
    assert split_sentences("Revenue grew. Costs declined.") == ["Revenue grew.", "Costs declined."]


def test_does_not_split_on_abbreviation():
    sentences = split_sentences("We operate in the U.S. and Canada. Growth was strong.")
    assert sentences == ["We operate in the U.S. and Canada.", "Growth was strong."]


def test_does_not_split_on_decimal_number():
    sentences = split_sentences("Revenue was $1.5 million this quarter. That beat estimates.")
    assert len(sentences) == 2
    assert "$1.5 million" in sentences[0]


def test_does_not_split_on_inc_abbreviation():
    sentences = split_sentences("We acquired Acme Inc. last year. Integration is complete.")
    assert sentences == ["We acquired Acme Inc. last year.", "Integration is complete."]


def test_handles_multiple_consecutive_sentences():
    text = "First point. Second point. Third point."
    assert split_sentences(text) == ["First point.", "Second point.", "Third point."]


def test_empty_text_returns_empty_list():
    assert split_sentences("") == []


def test_collapses_internal_whitespace():
    sentences = split_sentences("Too   many    spaces  here. Next sentence.")
    assert sentences[0] == "Too many spaces here."
