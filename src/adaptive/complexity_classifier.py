"""
src/adaptive/complexity_classifier.py

Query complexity classification for AdaptiveRAG.

Classifies an incoming query into one of three tiers so the strategy
selector (src/adaptive/strategy_selector.py) can route it to the cheapest
pipeline capable of answering it correctly:

    simple   — single fact lookup (date, name, definition), answerable
               from one short passage with no rewriting needed
    moderate — needs precise retrieval but the answer lives in a single
               document; benefits from query rewriting + re-ranking
    complex  — requires connecting information across two or more
               entities/documents (multi-hop reasoning)

This follows the routing philosophy of Adaptive-RAG (Jeong et al.,
NAACL 2024): not every query needs the most expensive retrieval strategy,
and routing by complexity reduces average latency/cost with minimal
quality loss on simple queries.

Two interchangeable implementations are provided:
    - LLMComplexityClassifier : zero-shot prompted LLM (default, no
      training data needed, slower per-call)
    - HeuristicComplexityClassifier : fast rule-based fallback using
      surface features (question length, multiple entities, comparison
      keywords) — useful when you want zero LLM latency overhead, or as
      a sanity-check baseline against the LLM classifier

Future work (noted in Notebook 04): replace LLMComplexityClassifier with
a fine-tuned DistilBERT/T5-small classifier for production-grade latency.
"""

from __future__ import annotations

import logging
import re
from enum import Enum
from typing import Optional

from langchain.prompts import PromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import Runnable

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Complexity tiers
# ──────────────────────────────────────────────────────────────────────────────

class ComplexityTier(str, Enum):
    """The three routing tiers AdaptiveRAG dispatches queries to."""

    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"

    @classmethod
    def from_string(cls, value: str) -> "ComplexityTier":
        """
        Safely parse a raw string (e.g. LLM output) into a ComplexityTier,
        defaulting to MODERATE if the string doesn't match any known tier.

        Args:
            value: raw string, expected to contain 'simple', 'moderate',
                   or 'complex' (case-insensitive)

        Returns:
            The matching ComplexityTier, or ComplexityTier.MODERATE as a
            safe middle-ground default if parsing fails
        """
        normalized = value.strip().lower()
        for tier in cls:
            if tier.value in normalized:
                return tier
        logger.warning(
            f"Could not parse complexity tier from {value!r}; defaulting to MODERATE"
        )
        return cls.MODERATE


# ──────────────────────────────────────────────────────────────────────────────
# LLM-based classifier (default)
# ──────────────────────────────────────────────────────────────────────────────

CLASSIFY_PROMPT_TEMPLATE = """Classify the complexity of the following question into exactly \
one category:

- simple   : asks for a single fact (date, name, definition) answerable from one short passage
- moderate : needs specific/precise retrieval but the answer lives in a single document
- complex  : requires connecting information across two or more different entities/documents (multi-hop reasoning)

Return ONLY one word: simple, moderate, or complex.

Question: {question}
Category:"""


class LLMComplexityClassifier:
    """
    Zero-shot LLM-based complexity classifier.

    Usage:
        classifier = LLMComplexityClassifier(llm)
        tier = classifier.classify("When was Elon Musk born?")
        # tier == ComplexityTier.SIMPLE
    """

    def __init__(self, llm: Runnable, prompt: Optional[PromptTemplate] = None):
        """
        Args:
            llm: any LangChain-compatible chat model or LLM
            prompt: optional custom PromptTemplate. Defaults to the
                    built-in classification prompt if not provided.
        """
        self.llm = llm
        self.prompt = prompt or PromptTemplate(
            input_variables=["question"], template=CLASSIFY_PROMPT_TEMPLATE
        )
        self._chain = self.prompt | self.llm | StrOutputParser()

    def classify(self, question: str) -> ComplexityTier:
        """
        Classify a single query's complexity.

        Args:
            question: the user's query

        Returns:
            A ComplexityTier. Falls back to ComplexityTier.MODERATE (with a
            logged warning) if the LLM call fails, so a transient error
            never crashes the routing pipeline — moderate is the safest
            default since it never skips retrieval entirely.

        Raises:
            ValueError: if question is empty or whitespace-only
        """
        if not question or not question.strip():
            raise ValueError("Cannot classify an empty question")

        try:
            raw = self._chain.invoke({"question": question})
        except Exception as e:
            logger.warning(
                f"Complexity classification failed ({e}); defaulting to MODERATE"
            )
            return ComplexityTier.MODERATE

        tier = ComplexityTier.from_string(raw)
        logger.info(f"Classified [{tier.value}]: {question!r}")
        return tier

    def classify_batch(self, questions: list[str]) -> list[ComplexityTier]:
        """
        Classify multiple queries sequentially.

        Args:
            questions: list of user queries

        Returns:
            List of ComplexityTier values, same order and length as input
        """
        return [self.classify(q) for q in questions]


# ──────────────────────────────────────────────────────────────────────────────
# Heuristic classifier (fast, no LLM call — fallback / baseline)
# ──────────────────────────────────────────────────────────────────────────────

# Keywords that often signal a need to connect multiple entities/facts
_MULTIHOP_SIGNAL_WORDS = (
    "relationship between", "and when", "and what", "and who", "and how",
    "compare", "comparison", "connects", "connect", "both", "versus", " vs ",
)

# Keywords that often signal a simple single-fact lookup
_SIMPLE_SIGNAL_WORDS = (
    "when was", "when is", "when did", "where was", "where is",
    "who is", "who was", "what year", "how old",
)


class HeuristicComplexityClassifier:
    """
    Rule-based complexity classifier using surface-level features.

    Zero LLM latency — useful as a fast fallback, an offline baseline to
    compare against LLMComplexityClassifier, or in cost-constrained
    deployments. Generally less accurate than the LLM classifier on
    ambiguous queries.

    Usage:
        classifier = HeuristicComplexityClassifier()
        tier = classifier.classify("When was Elon Musk born?")
        # tier == ComplexityTier.SIMPLE
    """

    def __init__(
        self,
        simple_max_words: int = 8,
        complex_min_words: int = 15,
    ):
        """
        Args:
            simple_max_words: questions at or below this word count, with
                              no multi-hop signal words, are classified SIMPLE
            complex_min_words: questions at or above this word count are
                               more likely COMPLEX, especially combined with
                               multi-hop signal words
        """
        self.simple_max_words = simple_max_words
        self.complex_min_words = complex_min_words

    def classify(self, question: str) -> ComplexityTier:
        """
        Classify a single query's complexity using heuristics.

        Args:
            question: the user's query

        Returns:
            A ComplexityTier based on word count and signal-word matching

        Raises:
            ValueError: if question is empty or whitespace-only
        """
        if not question or not question.strip():
            raise ValueError("Cannot classify an empty question")

        normalized = question.strip().lower()
        word_count = len(normalized.split())

        has_multihop_signal = any(sig in normalized for sig in _MULTIHOP_SIGNAL_WORDS)
        has_simple_signal = any(
            normalized.startswith(sig) for sig in _SIMPLE_SIGNAL_WORDS
        )

        # Multi-hop signal words are a strong indicator regardless of length
        if has_multihop_signal:
            tier = ComplexityTier.COMPLEX
        elif word_count >= self.complex_min_words:
            tier = ComplexityTier.COMPLEX
        elif has_simple_signal and word_count <= self.simple_max_words:
            tier = ComplexityTier.SIMPLE
        elif word_count <= self.simple_max_words:
            tier = ComplexityTier.SIMPLE
        else:
            tier = ComplexityTier.MODERATE

        logger.info(
            f"Heuristic classified [{tier.value}] (words={word_count}, "
            f"multihop_signal={has_multihop_signal}): {question!r}"
        )
        return tier

    def classify_batch(self, questions: list[str]) -> list[ComplexityTier]:
        """
        Classify multiple queries sequentially.

        Args:
            questions: list of user queries

        Returns:
            List of ComplexityTier values, same order and length as input
        """
        return [self.classify(q) for q in questions]


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    test_questions = [
        "When was Elon Musk born?",
        "What rockets has SpaceX developed?",
        "What is the relationship between Tesla and the person who founded SpaceX?",
        "Compare the founding years of Tesla and SpaceX and explain who connects them.",
    ]

    print("=" * 70)
    print("Heuristic classifier (no LLM call):")
    print("=" * 70)
    heuristic = HeuristicComplexityClassifier()
    for q in test_questions:
        tier = heuristic.classify(q)
        print(f"  [{tier.value:<8}] {q}")

    # Only run the LLM classifier test if an API key is available
    # if os.getenv("OPENAI_API_KEY"):
    #     from langchain_openai import ChatOpenAI
    
        from langchain_community.llms import Ollama
    
        print("\n" + "=" * 70)
        print("LLM classifier:")
        print("=" * 70)
        llm = Ollama(model="llama3.1:8b", temperature=0.0,)
        llm_classifier = LLMComplexityClassifier(llm)
        for q in test_questions:
            tier = llm_classifier.classify(q)
            print(f"  [{tier.value:<8}] {q}")
    else:
        print("\n(Skipping LLM classifier test — OPENAI_API_KEY not set)")
