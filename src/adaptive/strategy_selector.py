"""
src/adaptive/strategy_selector.py

The AdaptiveRAG router: ties the complexity classifier to the three
retrieval tiers built in src/retrieval/, dispatching each query to the
cheapest pipeline that can answer it correctly.

    ComplexityTier.SIMPLE   → direct retrieval, no rewrite, no rerank
    ComplexityTier.MODERATE → query rewriting + cross-encoder re-ranking
    ComplexityTier.COMPLEX  → multi-hop decomposition + iterative retrieval

This module is the actual novel contribution of the AdaptiveRAG project:
Notebooks 01-03 each built one fixed pipeline; this module is what makes
the system "adaptive" rather than just "a RAG pipeline with extra steps".

Usage:
    from src.adaptive.strategy_selector import AdaptiveRAG

    adaptive_rag = AdaptiveRAG(llm=llm, retriever=retriever)
    result = adaptive_rag.run("What is the relationship between Tesla and the person who founded SpaceX?")
    print(result.answer, result.tier, result.latency_seconds)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional

from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import Runnable
from langchain_core.vectorstores import VectorStoreRetriever

from src.adaptive.complexity_classifier import (
    ComplexityTier,
    LLMComplexityClassifier,
    HeuristicComplexityClassifier,
)
from src.retrieval.query_rewriter import QueryRewriter
from src.retrieval.reranker import rerank_documents, get_reranker, DEFAULT_RERANKER_MODEL
from src.retrieval.multihop import MultiHopRetriever, DEFAULT_MAX_HOPS, DEFAULT_TOP_K_PER_HOP

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Defaults (mirror configs/config.yaml — keep these in sync)
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_TOP_K_SIMPLE = 5
DEFAULT_TOP_K_RERANK = 5

ANSWER_PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the \
provided context. If the answer is not in the context, say "I don't know based \
on the provided information."

Context:
{context}

Question: {question}

Answer:"""


# ──────────────────────────────────────────────────────────────────────────────
# Result container
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class AdaptiveRAGResult:
    """Structured result of one AdaptiveRAG run, including routing metadata."""

    question: str
    answer: str
    tier: ComplexityTier
    contexts: List[str] = field(default_factory=list)
    sub_questions: List[str] = field(default_factory=list)  # populated only for COMPLEX tier
    latency_seconds: float = 0.0


# ──────────────────────────────────────────────────────────────────────────────
# AdaptiveRAG router
# ──────────────────────────────────────────────────────────────────────────────

class AdaptiveRAG:
    """
    The full AdaptiveRAG system: classify query complexity, then dispatch
    to the matching tier pipeline.

    Usage:
        adaptive_rag = AdaptiveRAG(llm=llm, retriever=retriever)
        result = adaptive_rag.run("When was Elon Musk born?")
    """

    def __init__(
        self,
        llm: Runnable,
        retriever: VectorStoreRetriever,
        use_heuristic_classifier: bool = False,
        top_k_simple: int = DEFAULT_TOP_K_SIMPLE,
        top_k_rerank: int = DEFAULT_TOP_K_RERANK,
        max_hops: int = DEFAULT_MAX_HOPS,
        top_k_per_hop: int = DEFAULT_TOP_K_PER_HOP,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ):
        """
        Args:
            llm: any LangChain-compatible chat model or LLM, used for
                 classification, rewriting, decomposition, and answer
                 generation across all tiers
            retriever: a VectorStoreRetriever (e.g. from
                       src.retrieval.vector_store.get_retriever) shared
                       across all three tiers
            use_heuristic_classifier: if True, uses the fast rule-based
                       HeuristicComplexityClassifier instead of the LLM
                       classifier — trades some accuracy for zero
                       classification latency
            top_k_simple: number of chunks retrieved (no re-ranking) for
                          the SIMPLE tier
            top_k_rerank: number of chunks kept after re-ranking for the
                          MODERATE tier
            max_hops: max sub-questions for the COMPLEX tier's multi-hop
                      decomposition
            top_k_per_hop: chunks kept per hop in the COMPLEX tier
            reranker_model: HuggingFace cross-encoder model id, shared by
                            the MODERATE and COMPLEX tiers
        """
        self.llm = llm
        self.retriever = retriever
        self.top_k_simple = top_k_simple
        self.top_k_rerank = top_k_rerank

        # Classifier
        self.classifier = (
            HeuristicComplexityClassifier()
            if use_heuristic_classifier
            else LLMComplexityClassifier(llm)
        )

        # Shared components across tiers
        self.reranker = get_reranker(reranker_model)
        self.query_rewriter = QueryRewriter(llm)
        self.multihop_retriever = MultiHopRetriever(
            llm,
            retriever,
            max_hops=max_hops,
            top_k_per_hop=top_k_per_hop,
            reranker_model=reranker_model,
        )

        self._answer_chain = (
            PromptTemplate(
                input_variables=["context", "question"], template=ANSWER_PROMPT_TEMPLATE
            )
            | self.llm
            | StrOutputParser()
        )

        self._tier_dispatch = {
            ComplexityTier.SIMPLE: self._run_simple,
            ComplexityTier.MODERATE: self._run_moderate,
            ComplexityTier.COMPLEX: self._run_complex,
        }

    # ── Tier implementations ──────────────────────────────────────────────

    def _run_simple(self, question: str) -> tuple[str, List[str]]:
        """SIMPLE tier: direct retrieval, no rewrite, no rerank."""
        docs = self.retriever.invoke(question)[: self.top_k_simple]
        contexts = [d.page_content for d in docs]
        answer = self._answer_chain.invoke(
            {"context": "\n\n".join(contexts), "question": question}
        )
        return answer, contexts

    def _run_moderate(self, question: str) -> tuple[str, List[str]]:
        """MODERATE tier: query rewriting + cross-encoder re-ranking."""
        rewritten = self.query_rewriter.rewrite(question)
        raw_docs = self.retriever.invoke(rewritten)
        docs = rerank_documents(
            rewritten, raw_docs, top_n=self.top_k_rerank, reranker=self.reranker
        )
        contexts = [d.page_content for d in docs]
        answer = self._answer_chain.invoke(
            {"context": "\n\n".join(contexts), "question": question}
        )
        return answer, contexts

    def _run_complex(self, question: str) -> tuple[str, List[str], List[str]]:
        """COMPLEX tier: multi-hop decomposition + iterative retrieval."""
        result = self.multihop_retriever.run(question)
        return result.answer, result.contexts, result.sub_questions

    # ── Main entry point ──────────────────────────────────────────────────

    def run(self, question: str, verbose: bool = False) -> AdaptiveRAGResult:
        """
        Classify the question's complexity, then run the matching tier
        pipeline.

        Args:
            question: the user's query
            verbose: if True, logs the routing decision and timing

        Returns:
            An AdaptiveRAGResult with the answer, contexts, which tier was
            used, and end-to-end latency in seconds

        Raises:
            ValueError: if question is empty or whitespace-only
        """
        if not question or not question.strip():
            raise ValueError("Cannot run AdaptiveRAG on an empty question")

        t0 = time.time()

        tier = self.classifier.classify(question)
        dispatch_fn = self._tier_dispatch[tier]

        sub_questions: List[str] = []
        if tier == ComplexityTier.COMPLEX:
            answer, contexts, sub_questions = dispatch_fn(question)
        else:
            answer, contexts = dispatch_fn(question)

        latency = time.time() - t0

        if verbose:
            logger.info(
                f"[{tier.value}] ({latency:.2f}s) {question!r} → {answer[:80]!r}..."
            )

        return AdaptiveRAGResult(
            question=question,
            answer=answer,
            tier=tier,
            contexts=contexts,
            sub_questions=sub_questions,
            latency_seconds=latency,
        )

    def run_batch(
        self, questions: List[str], verbose: bool = False
    ) -> List[AdaptiveRAGResult]:
        """
        Run AdaptiveRAG on multiple queries sequentially.

        Args:
            questions: list of user queries
            verbose: if True, logs each routing decision

        Returns:
            List of AdaptiveRAGResult, same order and length as input
        """
        return [self.run(q, verbose=verbose) for q in questions]


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    from langchain_community.llms import Ollama

    from src.ingestion.loader import load_from_strings
    from src.ingestion.chunker import chunk_documents
    from src.retrieval.vector_store import build_index, get_retriever

    # Build a tiny demo knowledge base
    sample_texts = [
        "Elon Musk was born on June 28, 1971, in Pretoria, South Africa.",
        "Elon Musk founded SpaceX in 2002 with the goal of colonizing Mars.",
        "Elon Musk joined Tesla as chairman in 2004 and became CEO in 2008.",
        "Tesla produces electric vehicles, battery storage, and solar panels.",
        "SpaceX sent its first astronauts to the ISS in 2020.",
    ]
    docs = load_from_strings(
        sample_texts,
        sources=["musk_birth", "spacex_founding", "musk_tesla", "tesla_products", "spacex_iss"],
    )
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)
    vector_store = build_index(chunks)
    retriever = get_retriever(vector_store, top_k=10)

    llm = Ollama(model="llama3.1:8b", temperature=0.0,)

    adaptive_rag = AdaptiveRAG(llm=llm, retriever=retriever)

    test_questions = [
        "When was Elon Musk born?",
        "What does Tesla produce?",
        "What is the relationship between Tesla and the person who founded SpaceX?",
    ]

    for q in test_questions:
        result = adaptive_rag.run(q, verbose=True)
        print(f"\nQ: {result.question}")
        print(f"   Tier   : {result.tier.value}")
        print(f"   Answer : {result.answer}")
        print(f"   Latency: {result.latency_seconds:.2f}s")
