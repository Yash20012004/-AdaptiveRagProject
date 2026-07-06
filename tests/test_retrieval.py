"""
tests/test_retrieval.py

Unit tests for src/retrieval/ — vector store, query rewriting, and
multi-hop retrieval.

Tests here avoid real LLM calls (using fake_llm from conftest.py) and
real embedding model downloads where reasonably possible, but
build_index / similarity_search DO require sentence-transformers to
actually be installed, since there's no good fake substitute for a real
embedding space — these are marked accordingly so they can be skipped in
fully offline environments.
"""

from __future__ import annotations

import pytest

from src.ingestion.loader import load_from_strings
from src.ingestion.chunker import chunk_documents
from src.retrieval.vector_store import (
    build_index,
    save_index,
    load_index,
    get_retriever,
    similarity_search,
    add_documents,
)
from src.retrieval.query_rewriter import QueryRewriter


# ──────────────────────────────────────────────────────────────────────────────
# vector_store.py
# ──────────────────────────────────────────────────────────────────────────────

class TestBuildIndex:
    def test_build_index_from_documents(self, sample_documents):
        """build_index should produce a FAISS store with one vector per chunk."""
        chunks = chunk_documents(sample_documents, chunk_size=200, chunk_overlap=20)
        vector_store = build_index(chunks)
        assert vector_store.index.ntotal == len(chunks)

    def test_build_index_empty_raises(self):
        """An empty document list should raise ValueError, not silently
        build an empty/broken index."""
        with pytest.raises(ValueError, match="empty"):
            build_index([])

    def test_save_and_load_index_roundtrip(self, sample_documents, tmp_path):
        """An index saved to disk and reloaded should have the same vector
        count as the original — catches silent corruption on save/load."""
        chunks = chunk_documents(sample_documents, chunk_size=200, chunk_overlap=20)
        vector_store = build_index(chunks)

        save_path = str(tmp_path / "test_index")
        save_index(vector_store, save_path)

        reloaded = load_index(save_path)
        assert reloaded.index.ntotal == vector_store.index.ntotal

    def test_load_index_missing_path_raises(self, tmp_path):
        """Loading from a path that was never built should fail clearly,
        not with a cryptic FAISS internal error."""
        missing_path = str(tmp_path / "does_not_exist")
        with pytest.raises(FileNotFoundError):
            load_index(missing_path)


class TestSimilaritySearch:
    def test_similarity_search_returns_top_k(self, sample_documents):
        """similarity_search should return exactly top_k documents when
        the index has more chunks than top_k."""
        chunks = chunk_documents(sample_documents, chunk_size=200, chunk_overlap=20)
        vector_store = build_index(chunks)

        results = similarity_search(vector_store, "Who founded SpaceX?", top_k=2)
        assert len(results) == 2

    def test_similarity_search_relevant_result_present(self, sample_documents):
        """A query about SpaceX's founding should retrieve the chunk that
        actually mentions SpaceX's founding, somewhere in the top results."""
        chunks = chunk_documents(sample_documents, chunk_size=200, chunk_overlap=20)
        vector_store = build_index(chunks)

        results = similarity_search(vector_store, "Who founded SpaceX?", top_k=4)
        sources = [doc.metadata.get("source") for doc in results]
        assert "spacex_founding" in sources

    def test_similarity_search_empty_query_raises(self, sample_documents):
        """An empty or whitespace-only query should raise ValueError before
        ever touching FAISS."""
        chunks = chunk_documents(sample_documents, chunk_size=200, chunk_overlap=20)
        vector_store = build_index(chunks)

        with pytest.raises(ValueError, match="empty"):
            similarity_search(vector_store, "   ", top_k=2)

    def test_similarity_search_with_scores_attaches_metadata(self, sample_documents):
        """with_scores=True should attach a numeric similarity_score to
        every returned Document's metadata."""
        chunks = chunk_documents(sample_documents, chunk_size=200, chunk_overlap=20)
        vector_store = build_index(chunks)

        results = similarity_search(
            vector_store, "Tesla electric vehicles", top_k=2, with_scores=True
        )
        for doc in results:
            assert "similarity_score" in doc.metadata
            assert isinstance(doc.metadata["similarity_score"], float)


class TestRetriever:
    def test_get_retriever_invoke_returns_documents(self, sample_documents):
        """The retriever returned by get_retriever should expose a working
        .invoke(query) -> List[Document] interface."""
        chunks = chunk_documents(sample_documents, chunk_size=200, chunk_overlap=20)
        vector_store = build_index(chunks)
        retriever = get_retriever(vector_store, top_k=3)

        results = retriever.invoke("When was Tesla founded?")
        assert len(results) == 3
        assert all(hasattr(doc, "page_content") for doc in results)


class TestAddDocuments:
    def test_add_documents_increases_index_size(self, sample_documents):
        """add_documents should increase the index's vector count by exactly
        the number of new chunks added."""
        chunks = chunk_documents(sample_documents[:2], chunk_size=200, chunk_overlap=20)
        vector_store = build_index(chunks)
        initial_count = vector_store.index.ntotal

        new_chunks = chunk_documents(sample_documents[2:], chunk_size=200, chunk_overlap=20)
        add_documents(vector_store, new_chunks)

        assert vector_store.index.ntotal == initial_count + len(new_chunks)

    def test_add_documents_empty_raises(self, sample_documents):
        """Adding an empty document list should raise ValueError rather
        than silently doing nothing."""
        chunks = chunk_documents(sample_documents, chunk_size=200, chunk_overlap=20)
        vector_store = build_index(chunks)

        with pytest.raises(ValueError, match="empty"):
            add_documents(vector_store, [])


# ──────────────────────────────────────────────────────────────────────────────
# query_rewriter.py — uses fake_llm, no real API calls
# ──────────────────────────────────────────────────────────────────────────────

class TestQueryRewriter:
    def test_rewrite_returns_llm_output(self, fake_llm_factory):
        """QueryRewriter should return whatever the LLM produces (stripped),
        not the original question, when the LLM call succeeds."""
        llm = fake_llm_factory({"Original question": "rewritten search query text"})
        rewriter = QueryRewriter(llm)

        result = rewriter.rewrite("Who founded SpaceX?")
        assert result == "rewritten search query text"

    def test_rewrite_falls_back_on_llm_failure(self, monkeypatch, fake_llm):
        """If the underlying LLM call raises, rewrite() should fall back to
        returning the original question rather than propagating the
        exception and crashing the retrieval pipeline."""
        rewriter = QueryRewriter(fake_llm)

        def _raise(*args, **kwargs):
            raise RuntimeError("simulated API failure")

        monkeypatch.setattr(rewriter._chain, "invoke", _raise)

        original = "Who founded SpaceX?"
        result = rewriter.rewrite(original)
        assert result == original

    def test_rewrite_empty_question_raises(self, fake_llm):
        """An empty question should raise ValueError before ever calling
        the LLM."""
        rewriter = QueryRewriter(fake_llm)
        with pytest.raises(ValueError, match="empty"):
            rewriter.rewrite("")
