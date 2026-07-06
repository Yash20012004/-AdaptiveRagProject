"""
src/retrieval/multihop.py

Multi-hop iterative retrieval for AdaptiveRAG.

Handles compositional queries that cannot be answered from a single
retrieval pass, e.g. "What is the relationship between Tesla and the
person who founded SpaceX?" — answering this requires first discovering
WHO founded SpaceX, then retrieving information connecting that person
to Tesla.

Pipeline per query:
    1. Decompose the question into an ordered list of sub-questions
    2. For each sub-question (after the first), refine it using context
       accumulated from earlier hops (resolves pronouns/vague references)
    3. Retrieve + re-rank chunks for the (refined) sub-question
    4. Accumulate all hop contexts
    5. Synthesize a final answer from the combined context

This follows the decomposition pattern used in RQ-RAG (Chan et al., 2024)
and is the "complex" tier of AdaptiveRAG's adaptive routing strategy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import Runnable
from langchain_core.vectorstores import VectorStoreRetriever

from src.retrieval.reranker import rerank_documents, get_reranker, DEFAULT_RERANKER_MODEL

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Defaults (mirror configs/config.yaml — keep these in sync)
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_MAX_HOPS = 3
DEFAULT_TOP_K_PER_HOP = 3


# ──────────────────────────────────────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────────────────────────────────────

DECOMPOSE_PROMPT_TEMPLATE = """You are a reasoning planner. Break down the following complex \
question into a sequence of simpler sub-questions that, when answered in order, \
would allow someone to answer the original question.

Rules:
- Use at most {max_hops} sub-questions
- If the question is already simple (single-hop), return just 1 sub-question (the question itself)
- Each sub-question should be answerable independently using a knowledge base
- Return ONLY a numbered list, no explanation

Question: {question}

Sub-questions:"""

REFINE_PROMPT_TEMPLATE = """Given the context gathered so far, refine the following \
sub-question to be more specific if needed (e.g., replace a pronoun or vague \
reference with the actual entity name found in the context). If no refinement \
is needed, return the sub-question unchanged.

Context so far:
{accumulated_context}

Sub-question: {subquestion}

Refined sub-question (return ONLY the question):"""

SYNTHESIS_PROMPT_TEMPLATE = """You are a helpful assistant. The context below was gathered \
across multiple retrieval hops to answer a multi-part question. Synthesize a \
single, complete, well-reasoned answer using ONLY this context. If the answer \
isn't fully supported, say what is missing.

Context (organized by hop):
{context}

Original question: {question}

Final answer:"""


# ──────────────────────────────────────────────────────────────────────────────
# Result container
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class MultiHopResult:
    """Structured result of a multi-hop retrieval + synthesis run."""

    question: str
    answer: str
    sub_questions: List[str] = field(default_factory=list)
    hop_contexts: List[str] = field(default_factory=list)
    source_documents: List[Document] = field(default_factory=list)

    @property
    def contexts(self) -> List[str]:
        """Flat list of chunk text from all hops — convenient for RAGAS evaluation."""
        return [doc.page_content for doc in self.source_documents]

    @property
    def num_hops(self) -> int:
        return len(self.sub_questions)


# ──────────────────────────────────────────────────────────────────────────────
# Multi-hop retriever class
# ──────────────────────────────────────────────────────────────────────────────

class MultiHopRetriever:
    """
    Orchestrates query decomposition, iterative retrieval, and answer synthesis.

    Usage:
        mh = MultiHopRetriever(llm, retriever, max_hops=3)
        result = mh.run("What is the relationship between Tesla and the person who founded SpaceX?")
        print(result.answer)
    """

    def __init__(
        self,
        llm: Runnable,
        retriever: VectorStoreRetriever,
        max_hops: int = DEFAULT_MAX_HOPS,
        top_k_per_hop: int = DEFAULT_TOP_K_PER_HOP,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
    ):
        """
        Args:
            llm: any LangChain-compatible chat model or LLM
            retriever: a VectorStoreRetriever (e.g. from
                       src.retrieval.vector_store.get_retriever) used for the
                       bi-encoder retrieval step within each hop
            max_hops: hard cap on number of sub-questions / retrieval rounds,
                      to prevent runaway loops on pathological decompositions
            top_k_per_hop: number of re-ranked chunks to keep per hop
            reranker_model: HuggingFace cross-encoder model id used to
                            re-rank each hop's candidates
        """
        self.llm = llm
        self.retriever = retriever
        self.max_hops = max_hops
        self.top_k_per_hop = top_k_per_hop
        self.reranker = get_reranker(reranker_model)

        self._decompose_chain = (
            PromptTemplate(
                input_variables=["question", "max_hops"],
                template=DECOMPOSE_PROMPT_TEMPLATE,
            )
            | self.llm
            | StrOutputParser()
        )
        self._refine_chain = (
            PromptTemplate(
                input_variables=["subquestion", "accumulated_context"],
                template=REFINE_PROMPT_TEMPLATE,
            )
            | self.llm
            | StrOutputParser()
        )
        self._synthesis_chain = (
            PromptTemplate(
                input_variables=["question", "context"],
                template=SYNTHESIS_PROMPT_TEMPLATE,
            )
            | self.llm
            | StrOutputParser()
        )

    # ── Internal helpers ──────────────────────────────────────────────────

    def _decompose(self, question: str) -> List[str]:
        """Break a complex question into an ordered list of sub-questions."""
        raw = self._decompose_chain.invoke(
            {"question": question, "max_hops": self.max_hops}
        )
        return self._parse_subquestions(raw)[: self.max_hops]

    @staticmethod
    def _parse_subquestions(raw_output: str) -> List[str]:
        """Parse a numbered-list LLM response into a clean list of strings."""
        subqs = []
        for line in raw_output.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            cleaned = line.lstrip("0123456789.-) ").strip()
            if cleaned:
                subqs.append(cleaned)
        return subqs

    def _refine_subquestion(self, subquestion: str, accumulated_context: str) -> str:
        """Resolve references in a sub-question using context from prior hops."""
        if not accumulated_context.strip():
            return subquestion
        try:
            return self._refine_chain.invoke(
                {"subquestion": subquestion, "accumulated_context": accumulated_context}
            ).strip()
        except Exception as e:
            logger.warning(f"Hop refinement failed ({e}); using sub-question as-is")
            return subquestion

    # ── Main entry point ──────────────────────────────────────────────────

    def run(self, question: str, verbose: bool = False) -> MultiHopResult:
        """
        Execute the full multi-hop pipeline: decompose → iterative retrieve
        → synthesize.

        Args:
            question: the original (potentially complex) user question
            verbose: if True, logs each hop's sub-question, refined query,
                     and retrieved chunks

        Returns:
            A MultiHopResult containing the final answer, sub-questions,
            per-hop context strings, and all retrieved source Documents

        Raises:
            ValueError: if question is empty or whitespace-only
        """
        if not question or not question.strip():
            raise ValueError("Cannot run multi-hop retrieval on an empty question")

        sub_questions = self._decompose(question)
        if verbose:
            logger.info(f"Decomposed into {len(sub_questions)} sub-question(s)")

        accumulated_context = ""
        hop_contexts: List[str] = []
        all_source_docs: List[Document] = []

        for hop_idx, subq in enumerate(sub_questions, start=1):
            refined_subq = (
                self._refine_subquestion(subq, accumulated_context)
                if hop_idx > 1
                else subq
            )

            raw_docs = self.retriever.invoke(refined_subq)
            reranked_docs = rerank_documents(
                refined_subq, raw_docs, top_n=self.top_k_per_hop, reranker=self.reranker
            )

            hop_context_str = "\n".join(d.page_content for d in reranked_docs)
            hop_contexts.append(hop_context_str)
            all_source_docs.extend(reranked_docs)

            accumulated_context += f"\n[Hop {hop_idx}: {refined_subq}]\n{hop_context_str}\n"

            if verbose:
                logger.info(
                    f"Hop {hop_idx}: {refined_subq!r} → {len(reranked_docs)} chunk(s)"
                )

        answer = self._synthesis_chain.invoke(
            {"question": question, "context": accumulated_context.strip()}
        )

        return MultiHopResult(
            question=question,
            answer=answer,
            sub_questions=sub_questions,
            hop_contexts=hop_contexts,
            source_documents=all_source_docs,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    from langchain_openai import ChatOpenAI

    from src.ingestion.loader import load_from_strings
    from src.ingestion.chunker import chunk_documents
    from src.retrieval.vector_store import build_index, get_retriever

    # Build a tiny demo knowledge base
    sample_texts = [
        "Elon Musk founded SpaceX in 2002 with the goal of colonizing Mars.",
        "Elon Musk joined Tesla as chairman in 2004 and became CEO in 2008.",
        "Tesla produces electric vehicles, battery storage, and solar panels.",
        "SpaceX sent its first astronauts to the ISS in 2020.",
    ]
    docs = load_from_strings(
        sample_texts, sources=["spacex_founding", "musk_tesla", "tesla_products", "spacex_iss"]
    )
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)
    vs = build_index(chunks)
    retriever = get_retriever(vs, top_k=10)
    from langchain_community.llms import Ollama
    llm = Ollama(
        model="llama3.1:8b", temperature=0
    )

    mh = MultiHopRetriever(llm, retriever, max_hops=3, top_k_per_hop=2)

    question = "What is the relationship between Tesla and the person who founded SpaceX?"
    result = mh.run(question, verbose=True)

    print(f"\nQuestion: {result.question}")
    print(f"Sub-questions ({result.num_hops}):")
    for i, sq in enumerate(result.sub_questions, 1):
        print(f"  Hop {i}: {sq}")
    print(f"\nAnswer: {result.answer}")
