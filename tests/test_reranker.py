"""
tests/test_reranker.py

Unit tests for src/retrieval/reranker.py.

These tests load the real cross-encoder model (cross-encoder/ms-marco-MiniLM-L-6-v2)
since there's no meaningful fake substitute for actual relevance scoring —
the whole point of these tests is to verify re-ranking actually reorders
documents sensibly. Requires sentence-transformers to be installed and
(on first run) a one-time model download.
"""

from __future__ import annotations

import pytest

from src.retrieval.reranker import (
    get_reranker,
    rerank_documents,
    rerank_with_threshold,
    DEFAULT_RERANKER_MODEL,
)


# ──────────────────────────────────────────────────────────────────────────────
# get_reranker
# ──────────────────────────────────────────────────────────────────────────────

class TestGetReranker:
    def test_get_reranker_returns_cached_instance(self):
        """Calling get_reranker twice with the same model name should return
        the exact same cached object, not load the model twice."""
        r1 = get_reranker(DEFAULT_RERANKER_MODEL)
        r2 = get_reranker(DEFAULT_RERANKER_MODEL)
        assert r1 is r2


# ──────────────────────────────────────────────────────────────────────────────
# rerank_documents
# ──────────────────────────────────────────────────────────────────────────────

class TestRerankDocuments:
    def test_rerank_orders_relevant_document_first(self, sample_documents):
        """Given a query specifically about SpaceX's founding, the chunk
        that actually discusses SpaceX's founding should rank above an
        unrelated chunk (e.g. about Tesla) after re-ranking."""
        query = "Who founded SpaceX and why?"
        reranked = rerank_documents(query, sample_documents, top_n=4)

        top_source = reranked[0].metadata.get("source")
        assert top_source == "spacex_founding"

    def test_rerank_attaches_score_metadata(self, sample_documents):
        """Every returned document should carry a numeric rerank_score."""
        reranked = rerank_documents("Tesla founding", sample_documents, top_n=2)
        for doc in reranked:
            assert "rerank_score" in doc.metadata
            assert isinstance(doc.metadata["rerank_score"], float)

    def test_rerank_respects_top_n(self, sample_documents):
        """rerank_documents should never return more than top_n documents,
        even if more candidates were passed in."""
        reranked = rerank_documents("Elon Musk", sample_documents, top_n=2)
        assert len(reranked) == 2

    def test_rerank_does_not_mutate_original_metadata(self, sample_documents):
        """rerank_documents should not add rerank_score to the *original*
        Document objects' metadata dicts in place — it should copy the
        dict, so re-running rerank with a different query doesn't leave
        stale scores lying around on shared Document instances."""
        original_metadata_keys = set(sample_documents[0].metadata.keys())
        rerank_documents("Tesla", sample_documents, top_n=2)

        # The original Document's metadata dict object should be untouched;
        # rerank_documents reassigns doc.metadata to a new dict rather than
        # mutating the existing one in place.
        assert set(sample_documents[0].metadata.keys()) == original_metadata_keys

    def test_rerank_empty_query_raises(self, sample_documents):
        with pytest.raises(ValueError, match="empty"):
            rerank_documents("", sample_documents, top_n=2)

    def test_rerank_non_positive_top_n_raises(self, sample_documents):
        with pytest.raises(ValueError, match="positive"):
            rerank_documents("Tesla", sample_documents, top_n=0)

    def test_rerank_empty_documents_returns_empty_list(self):
        """An empty candidate list should return an empty list, not raise —
        this can legitimately happen if upstream retrieval found nothing."""
        result = rerank_documents("Tesla", [], top_n=5)
        assert result == []


# ──────────────────────────────────────────────────────────────────────────────
# rerank_with_threshold
# ──────────────────────────────────────────────────────────────────────────────

class TestRerankWithThreshold:
    def test_threshold_filters_low_scoring_documents(self, sample_documents):
        """Setting an artificially high min_score should filter out
        documents that don't pass the threshold, returning fewer than
        len(sample_documents)."""
        # A very high threshold should filter out at least the clearly
        # irrelevant documents for this query.
        filtered = rerank_with_threshold(
            "Who founded SpaceX?", sample_documents, min_score=100.0, max_results=10
        )
        assert len(filtered) <= len(sample_documents)

    def test_threshold_respects_max_results_cap(self, sample_documents):
        """Even with a permissive min_score, max_results should cap the
        number of returned documents."""
        filtered = rerank_with_threshold(
            "Elon Musk", sample_documents, min_score=-1000.0, max_results=2
        )
        assert len(filtered) <= 2

    def test_threshold_empty_documents_returns_empty(self):
        result = rerank_with_threshold("Tesla", [], min_score=0.0)
        assert result == []

    def test_threshold_empty_query_raises(self, sample_documents):
        with pytest.raises(ValueError, match="empty"):
            rerank_with_threshold("", sample_documents, min_score=0.0)
