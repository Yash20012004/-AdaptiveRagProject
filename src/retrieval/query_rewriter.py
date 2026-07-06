"""
src/retrieval/query_rewriter.py

LLM-based query rewriting for AdaptiveRAG.

Addresses the vocabulary mismatch problem between informal user queries and
formal document language (Ma et al., EMNLP 2023 — "Query Rewriting in
Retrieval-Augmented Large Language Models"). A query like "who made spacex"
gets rewritten into something closer to how the answer is actually phrased
in the knowledge base, e.g. "Who founded SpaceX and when was it established?"

This module is intentionally LLM-agnostic: pass in any LangChain-compatible
chat model (ChatOpenAI, Ollama, etc.) and it will work.
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain.prompts import PromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import Runnable

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Prompt
# ──────────────────────────────────────────────────────────────────────────────

REWRITE_PROMPT_TEMPLATE = """You are an expert at reformulating search queries to improve \
document retrieval from a knowledge base.

Given the original question below, rewrite it into a clearer, more specific \
search query that:
- Expands abbreviations and acronyms
- Makes implicit entities and relationships explicit
- Uses keywords likely to appear in relevant documents
- Keeps the core intent of the original question

Return ONLY the rewritten query. No explanation, no preamble.

Original question: {question}
Rewritten query:"""


def build_rewrite_prompt() -> PromptTemplate:
    """
    Construct the query rewriting PromptTemplate.

    Returns:
        A PromptTemplate with a single input variable: 'question'
    """
    return PromptTemplate(
        input_variables=["question"],
        template=REWRITE_PROMPT_TEMPLATE,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Rewriter class
# ──────────────────────────────────────────────────────────────────────────────

class QueryRewriter:
    """
    Wraps an LLM + prompt into a callable query rewriter.

    Usage:
        rewriter = QueryRewriter(llm)
        better_query = rewriter.rewrite("who made spacex")
    """

    def __init__(self, llm: Runnable, prompt: Optional[PromptTemplate] = None):
        """
        Args:
            llm: any LangChain-compatible chat model or LLM (ChatOpenAI, Ollama, etc.)
            prompt: optional custom PromptTemplate. Defaults to the built-in
                    rewrite prompt if not provided.
        """
        self.llm = llm
        self.prompt = prompt or build_rewrite_prompt()
        self._chain = self.prompt | self.llm | StrOutputParser()

    def rewrite(self, question: str) -> str:
        """
        Rewrite a single query.

        Args:
            question: the original user query

        Returns:
            The rewritten query string. Falls back to the original question
            (with a logged warning) if the LLM call fails or returns empty
            output, so a transient LLM error never breaks the retrieval
            pipeline outright.

        Raises:
            ValueError: if question is empty or whitespace-only
        """
        if not question or not question.strip():
            raise ValueError("Cannot rewrite an empty question")

        try:
            rewritten = self._chain.invoke({"question": question}).strip()
        except Exception as e:
            logger.warning(
                f"Query rewriting failed ({e}); falling back to original query"
            )
            return question

        if not rewritten:
            logger.warning("Rewriter returned empty output; falling back to original query")
            return question

        logger.info(f"Rewrote query: {question!r} → {rewritten!r}")
        return rewritten

    def rewrite_batch(self, questions: list[str]) -> list[str]:
        """
        Rewrite multiple queries sequentially.

        Args:
            questions: list of original user queries

        Returns:
            List of rewritten queries, same order and length as input
        """
        return [self.rewrite(q) for q in questions]


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    from langchain_openai import ChatOpenAI

    from langchain_community.llms import Ollama
    llm = Ollama(
        model="llama3.1:8b",
        temperature=0
    )

    rewriter = QueryRewriter(llm)

    test_queries = [
        "who made spacex",
        "Which company did Elon Musk found in order to reach Mars, and when did it first send humans to the ISS?",
        "tell me about RAG",
    ]

    for q in test_queries:
        print(f"Original : {q}")
        print(f"Rewritten: {rewriter.rewrite(q)}")
        print()
