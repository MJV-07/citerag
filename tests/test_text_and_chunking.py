import pytest

from citerag.chunking import chunk_document
from citerag.text import split_answer_sentences, split_sentences, stem, tokenize
from citerag.types import Document


def test_tokenize_drops_stopwords_and_stems_plurals():
    assert tokenize("What are the Pro plans?") == ["pro", "plan"]


def test_stem_leaves_words_ending_in_ss_us_is_alone():
    assert stem("business") == "business"
    assert stem("status") == "status"
    assert stem("analysis") == "analysis"
    assert stem("policies") == "policy"


def test_split_sentences_requires_capital_after_period():
    text = "Version 1.2 is out. It is fast. See docs."
    assert split_sentences(text) == ["Version 1.2 is out.", "It is fast.", "See docs."]


def test_split_sentences_empty():
    assert split_sentences("   \n ") == []


def test_split_answer_sentences_keeps_trailing_markers_attached():
    text = "Refunds take 5 days. [1] Fees are not refunded [2]."
    assert split_answer_sentences(text) == ["Refunds take 5 days. [1]", "Fees are not refunded [2]."]


def test_split_answer_sentences_leading_marker_with_following_sentence():
    text = "First claim. [1] Second claim here."
    assert split_answer_sentences(text) == ["First claim. [1]", "Second claim here."]


def _doc(n_sentences: int) -> Document:
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(n_sentences))
    return Document(doc_id="d", title="T", text=text)


def test_chunking_respects_max_words_and_overlap():
    chunks = chunk_document(_doc(6), max_words=16, overlap=1)
    assert len(chunks) > 1
    assert all(c.doc_id == "d" for c in chunks)
    assert [c.chunk_id for c in chunks] == [f"d#{i}" for i in range(len(chunks))]
    # the last sentence of each chunk reappears at the start of the next one
    for a, b in zip(chunks, chunks[1:]):
        assert a.text.split(". ")[-1].rstrip(".") in b.text


def test_chunking_covers_every_sentence():
    doc = _doc(7)
    chunks = chunk_document(doc, max_words=16, overlap=1)
    joined = " ".join(c.text for c in chunks)
    for i in range(7):
        assert f"Sentence number {i} " in joined


def test_chunking_no_overlap_does_not_repeat_sentences():
    chunks = chunk_document(_doc(4), max_words=16, overlap=0)
    total = sum(c.text.count("Sentence number") for c in chunks)
    assert total == 4


def test_long_single_sentence_still_becomes_a_chunk():
    doc = Document("d", "word " * 100 + "end.")
    assert len(chunk_document(doc, max_words=10)) == 1


def test_chunking_rejects_bad_arguments():
    with pytest.raises(ValueError):
        chunk_document(_doc(1), max_words=0)
    with pytest.raises(ValueError):
        chunk_document(_doc(1), overlap=-1)


def test_chunk_searchable_includes_title():
    chunk = chunk_document(Document("d", "Hello there.", title="Greetings"))[0]
    assert chunk.searchable.startswith("Greetings.")
