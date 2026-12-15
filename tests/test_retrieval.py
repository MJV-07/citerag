import numpy as np
import pytest

from citerag.bm25 import BM25Index
from citerag.embeddings import HashingEmbedder
from citerag.index import HybridIndex, rrf_fuse
from citerag.types import Chunk


def test_bm25_ranks_matching_doc_first():
    bm25 = BM25Index().fit(["refund policy for annual plans", "rate limits per minute", "data retention"])
    ranked = bm25.search("annual refund", top_k=3)
    assert ranked[0][0] == 0
    assert all(score > 0 for _, score in ranked)


def test_bm25_unknown_terms_return_nothing():
    bm25 = BM25Index().fit(["alpha beta", "gamma delta"])
    assert bm25.search("zzz qqq", top_k=3) == []


def test_bm25_rejects_bad_top_k_and_params():
    with pytest.raises(ValueError):
        BM25Index().fit(["a b"]).search("a", top_k=0)
    with pytest.raises(ValueError):
        BM25Index(b=2.0)


def test_bm25_unseen_terms_have_highest_idf():
    bm25 = BM25Index().fit(["common word", "common thing", "rare gem"])
    assert bm25.idf("neverseen") > bm25.idf("rare") > bm25.idf("common")


def test_coverage_is_weighted_toward_rare_terms():
    bm25 = BM25Index().fit(["alpha beta", "alpha gamma", "alpha delta"])
    assert bm25.coverage(["alpha"], ["alpha"]) == pytest.approx(1.0)
    assert bm25.coverage(["alpha", "neverseen"], ["alpha"]) < 0.3
    assert bm25.coverage([], ["alpha"]) == 0.0


def test_coverage_matches_word_variants():
    bm25 = BM25Index().fit(["response time", "other text"])
    assert bm25.coverage(["respond"], ["response"]) == pytest.approx(1.0)
    assert bm25.coverage(["plan"], ["plant"]) == 0.0  # too short to fuzzy-match


def test_hashing_embedder_is_deterministic_and_normalised():
    emb = HashingEmbedder(dim=128)
    a = emb.embed(["refund policy", "refund policy"])
    assert np.allclose(a[0], a[1])
    assert np.linalg.norm(a[0]) == pytest.approx(1.0, abs=1e-5)
    assert not np.any(emb.embed(["the of and"])[0])  # only stopwords -> zero vector


def test_hashing_embedder_prefers_morphological_neighbours():
    emb = HashingEmbedder()
    q, close, far = emb.embed(["refunding customers", "refunds for customer", "encryption keys"])
    assert float(q @ close) > float(q @ far)


def test_rrf_rewards_items_ranked_well_in_both_lists():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]], k=60)
    order = [i for i, _ in fused]
    assert order[0] == 1  # rank 1 + rank 2 beats 3 (rank 3 + rank 1)
    assert set(order) == {1, 2, 3, 4}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_is_deterministic_on_ties():
    assert rrf_fuse([[5], [7]]) == rrf_fuse([[5], [7]])
    assert [i for i, _ in rrf_fuse([[5], [7]])] == [5, 7]


def test_hybrid_index_modes_and_validation(index: HybridIndex):
    for mode in ("hybrid", "bm25", "dense"):
        hits = index.search("refund annual plan", top_k=3, mode=mode)
        assert 1 <= len(hits) <= 3
        assert hits[0].chunk.doc_id == "refund-policy"
    with pytest.raises(ValueError):
        index.search("x", mode="nope")
    with pytest.raises(ValueError):
        index.search("x", top_k=0)


def test_hybrid_hits_record_component_ranks(index: HybridIndex):
    hit = index.search("API rate limit per minute", top_k=1)[0]
    assert hit.chunk.doc_id == "rate-limits"
    assert hit.bm25_rank is not None


def test_empty_index_rejected():
    with pytest.raises(ValueError):
        HybridIndex([])


def test_search_handles_query_with_no_content_words():
    idx = HybridIndex([Chunk("a#0", "a", "alpha beta gamma.")])
    assert idx.search("the of and", top_k=3) == []
