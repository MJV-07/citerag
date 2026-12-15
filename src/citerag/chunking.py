"""Sentence-aware chunking with sentence overlap."""

from __future__ import annotations

from citerag.text import split_sentences
from citerag.types import Chunk, Document


def chunk_document(doc: Document, max_words: int = 45, overlap: int = 1) -> list[Chunk]:
    """Split a document into chunks of whole sentences.

    A chunk is closed once adding the next sentence would exceed `max_words`
    (a single over-long sentence still becomes its own chunk). The last `overlap`
    sentences are repeated at the start of the next chunk so facts that straddle
    a boundary stay retrievable.
    """
    if max_words < 1:
        raise ValueError("max_words must be >= 1")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")

    chunks: list[Chunk] = []
    window: list[str] = []
    words = 0
    fresh = 0  # sentences in the window that were not carried over as overlap

    def make_chunk() -> Chunk:
        index = len(chunks)
        return Chunk(
            chunk_id=f"{doc.doc_id}#{index}",
            doc_id=doc.doc_id,
            text=" ".join(window),
            title=doc.title,
        )

    for sentence in split_sentences(doc.text):
        n_words = len(sentence.split())
        if window and fresh > 0 and words + n_words > max_words:
            chunks.append(make_chunk())
            window = window[-overlap:] if overlap else []
            words = sum(len(s.split()) for s in window)
            fresh = 0
        window.append(sentence)
        words += n_words
        fresh += 1

    if fresh > 0:
        chunks.append(make_chunk())
    return chunks
