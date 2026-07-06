"""
src/adaptive

The adaptive routing layer of AdaptiveRAG: classifies query complexity
and dispatches to the cheapest retrieval tier that can answer correctly.

This is the package that makes the system "adaptive" rather than just
"a RAG pipeline" — it's the actual novel contribution evaluated in
Notebook 04.

Typical usage:

    from src.adaptive.strategy_selector import AdaptiveRAG

    adaptive_rag = AdaptiveRAG(llm=llm, retriever=retriever)
    result = adaptive_rag.run("What is the relationship between Tesla and the person who founded SpaceX?")

    print(result.tier)      # ComplexityTier.COMPLEX
    print(result.answer)
    print(result.latency_seconds)
"""

from src.adaptive.complexity_classifier import (
    ComplexityTier,
    LLMComplexityClassifier,
    HeuristicComplexityClassifier,
)
from src.adaptive.strategy_selector import AdaptiveRAG, AdaptiveRAGResult

__all__ = [
    "ComplexityTier",
    "LLMComplexityClassifier",
    "HeuristicComplexityClassifier",
    "AdaptiveRAG",
    "AdaptiveRAGResult",
]
