"""
tests/test_pipeline.py

End-to-end integration tests for the full AdaptiveRAG pipeline
(src/adaptive/strategy_selector.py) and multi-hop retrieval
(src/retrieval/multihop.py).

These tests use a REAL FAISS index and REAL cross-encoder re-ranker
(there's no meaningful fake for embedding/reranking — the whole point is
verifying retrieval actually finds the right chunks), but a FAKE LLM for
classification/rewriting/decomposition/synthesis, since LLM call content
doesn't need to be real to test the pipeline's control flow and wiring.

Requires sentence-transformers (for embeddings + cross-encoder) to be
installed. No network/API calls are made — everything LLM-related is
stubbed via fake_llm_factory.
"""

from __future__ import annotations

import pytest

from src.ingestion.chunker import chunk_documents
from src.retrieval.vector_store import build_index, get_retriever
from src.retrieval.multihop import MultiHopRetriever
from src.adaptive.strategy_selector import AdaptiveRAG
from src.adaptive.complexity_classifier import ComplexityTier


@pytest.fixture
def real_retriever(sample_documents):
    """A real FAISS retriever (not faked) built from sample_documents,
    shared by the pipeline tests below."""
    chunks = chunk_documents(sample_documents, chunk_size=200, chunk_overlap=20)
    vector_store = build_index(chunks)
    return get_retriever(vector_store, top_k=10)


# ──────────────────────────────────────────────────────────────────────────────
# MultiHopRetriever — full decompose → retrieve → refine → synthesize loop
# ──────────────────────────────────────────────────────────────────────────────

class TestMultiHopRetriever:
    def test_run_returns_expected_result_shape(self, fake_llm_factory, real_retriever):
        """MultiHopRetriever.run() should return a MultiHopResult with a
        non-empty answer and at least one sub-question, end to end, using
        a fake LLM that always returns one canned sub-question and one
        canned final answer."""
        llm = fake_llm_factory(
            {
                "reasoning planner": "1. Who founded SpaceX?",
                "Synthesize a": "Elon Musk founded SpaceX.",
            }
        )
        mh = MultiHopRetriever(llm, real_retriever, max_hops=2, top_k_per_hop=2)

        result = mh.run("Who founded SpaceX?")

        assert result.answer == "Elon Musk founded SpaceX."
        assert result.num_hops >= 1
        assert len(result.contexts) > 0

    def test_run_respects_max_hops_cap(self, fake_llm_factory, real_retriever):
        """Even if the fake LLM's decomposition output contains more
        sub-questions than max_hops, the retriever should never execute
        more than max_hops retrieval rounds."""
        llm = fake_llm_factory(
            {
                "reasoning planner": (
                    "1. Who founded SpaceX?\n"
                    "2. When was Tesla founded?\n"
                    "3. What does Tesla produce?\n"
                    "4. Where is the ISS?\n"
                    "5. Who built the ISS?"
                ),
                "Synthesize a": "Combined answer.",
            }
        )
        mh = MultiHopRetriever(llm, real_retriever, max_hops=2, top_k_per_hop=2)

        result = mh.run("A very complex multi-part question?")
        assert result.num_hops <= 2

    def test_run_empty_question_raises(self, fake_llm_factory, real_retriever):
        llm = fake_llm_factory({})
        mh = MultiHopRetriever(llm, real_retriever)
        with pytest.raises(ValueError, match="empty"):
            mh.run("")


# ──────────────────────────────────────────────────────────────────────────────
# AdaptiveRAG — the full router
# ──────────────────────────────────────────────────────────────────────────────

class TestAdaptiveRAG:
    def test_simple_tier_routing(self, fake_llm_factory, real_retriever):
        """When the classifier returns 'simple', AdaptiveRAG should route
        through the simple (direct, no-rewrite) pipeline and the result's
        tier should reflect that."""
        llm = fake_llm_factory(
            {
                "Category": "simple",
                "Answer using ONLY": "Elon Musk was born in 1971.",
            }
        )
        adaptive_rag = AdaptiveRAG(llm=llm, retriever=real_retriever)

        result = adaptive_rag.run("When was Elon Musk born?")

        assert result.tier == ComplexityTier.SIMPLE
        assert result.answer == "Elon Musk was born in 1971."
        assert result.sub_questions == []  # only populated for COMPLEX tier

    def test_moderate_tier_routing(self, fake_llm_factory, real_retriever):
        """When the classifier returns 'moderate', AdaptiveRAG should run
        the rewrite+rerank pipeline."""
        llm = fake_llm_factory(
            {
                "Category": "moderate",
                "reformulating search queries": "SpaceX founding goals and mission",
                "Answer using ONLY": "SpaceX aims to colonize Mars.",
            }
        )
        adaptive_rag = AdaptiveRAG(llm=llm, retriever=real_retriever)

        result = adaptive_rag.run("What does SpaceX aim to achieve?")

        assert result.tier == ComplexityTier.MODERATE
        assert result.answer == "SpaceX aims to colonize Mars."

    def test_complex_tier_routing_populates_sub_questions(
        self, fake_llm_factory, real_retriever
    ):
        """When the classifier returns 'complex', AdaptiveRAG should run
        the multi-hop pipeline and populate sub_questions in the result —
        this is the field that distinguishes COMPLEX-tier results from
        the other two tiers."""
        llm = fake_llm_factory(
            {
                "Category": "complex",
                "reasoning planner": "1. Who founded SpaceX?\n2. Who is CEO of Tesla?",
                "Synthesize a": "Elon Musk connects both companies.",
            }
        )
        adaptive_rag = AdaptiveRAG(llm=llm, retriever=real_retriever)

        result = adaptive_rag.run(
            "What is the relationship between Tesla and the person who founded SpaceX?"
        )

        assert result.tier == ComplexityTier.COMPLEX
        assert len(result.sub_questions) > 0

    def test_run_records_latency(self, fake_llm_factory, real_retriever):
        """Every AdaptiveRAGResult should record a non-negative latency,
        regardless of which tier was used."""
        llm = fake_llm_factory({"Category": "simple", "Answer using ONLY": "An answer."})
        adaptive_rag = AdaptiveRAG(llm=llm, retriever=real_retriever)

        result = adaptive_rag.run("A simple question?")
        assert result.latency_seconds >= 0.0

    def test_run_batch_processes_all_questions(self, fake_llm_factory, real_retriever):
        """run_batch should return one result per input question, in order."""
        llm = fake_llm_factory({"Category": "simple", "Answer using ONLY": "An answer."})
        adaptive_rag = AdaptiveRAG(llm=llm, retriever=real_retriever)

        questions = ["Question one?", "Question two?", "Question three?"]
        results = adaptive_rag.run_batch(questions)

        assert len(results) == 3
        assert [r.question for r in results] == questions

    def test_run_empty_question_raises(self, fake_llm_factory, real_retriever):
        llm = fake_llm_factory({})
        adaptive_rag = AdaptiveRAG(llm=llm, retriever=real_retriever)
        with pytest.raises(ValueError, match="empty"):
            adaptive_rag.run("")

    def test_heuristic_classifier_flag_skips_llm_classification(
        self, fake_llm_factory, real_retriever
    ):
        """With use_heuristic_classifier=True, routing should not depend on
        the fake LLM returning a 'Category' response at all — only the
        heuristic rules matter for the routing decision itself."""
        # Deliberately do NOT provide a "Category" rule — if the heuristic
        # classifier is bypassed and the LLM classifier is used instead,
        # this would fall through to FAKE_LLM_DEFAULT_RESPONSE and get
        # parsed as MODERATE (the safe default), which would still pass
        # most assertions — so we check tier against what the heuristic
        # SHOULD produce for a clearly simple question.
        llm = fake_llm_factory({"Answer using ONLY": "Elon Musk was born in 1971."})
        adaptive_rag = AdaptiveRAG(
            llm=llm, retriever=real_retriever, use_heuristic_classifier=True
        )

        result = adaptive_rag.run("When was Elon Musk born?")
        assert result.tier == ComplexityTier.SIMPLE
