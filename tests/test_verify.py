import pytest

from citerag.verify import extract_citations, strip_citations, verify_answer

PASSAGES = {
    1: "Annual plans can be refunded within 30 days of the first charge.",
    2: "Usage overage charges are non-refundable.",
}


def test_extract_citations_handles_grouped_and_repeated_markers():
    assert extract_citations("Claim [1][2] and [2, 3].") == [1, 2, 3]


def test_strip_citations():
    assert strip_citations("Claim [1] here [2, 3].") == "Claim here."
    assert strip_citations("Claim [1].") == "Claim."


def test_supported_claim():
    v = verify_answer("Annual plans can be refunded within 30 days [1].", PASSAGES)
    assert v.all_supported and v.support_rate == 1.0
    assert v.claims[0].issue is None


def test_uncited_claim_is_flagged():
    v = verify_answer("Annual plans can be refunded within 30 days.", PASSAGES)
    assert not v.all_supported
    assert v.claims[0].issue == "uncited"


def test_invalid_citation_number_is_flagged():
    v = verify_answer("Annual plans can be refunded within 30 days [9].", PASSAGES)
    assert v.claims[0].issue == "invalid_citation"
    assert not v.claims[0].supported


def test_mixed_valid_and_invalid_citation_is_not_supported():
    v = verify_answer("Annual plans can be refunded within 30 days [1][9].", PASSAGES)
    assert v.claims[0].issue == "invalid_citation"
    assert not v.claims[0].supported


def test_citation_to_wrong_passage_is_unsupported():
    v = verify_answer("Annual plans can be refunded within 30 days [2].", PASSAGES)
    assert v.claims[0].issue == "unsupported"
    assert v.claims[0].score < 0.6


def test_partial_support_rate():
    answer = "Annual plans can be refunded within 30 days [1]. Pets are welcome in the office [2]."
    v = verify_answer(answer, PASSAGES)
    assert v.support_rate == pytest.approx(0.5)
    assert [c.supported for c in v.claims] == [True, False]


def test_answer_without_substantive_claims_is_not_supported():
    v = verify_answer("[1]", PASSAGES)
    assert v.claims == [] and not v.all_supported and v.support_rate == 0.0


def test_min_support_validation():
    with pytest.raises(ValueError):
        verify_answer("x [1].", PASSAGES, min_support=1.5)
