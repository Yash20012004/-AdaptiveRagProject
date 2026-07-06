"""
tests/conftest.py

Shared pytest fixtures for the AdaptiveRAG test suite.

Fixtures here avoid hitting any real LLM/API — tests that need an `llm`
should accept the `fake_llm` fixture (a deterministic stub) rather than
constructing a real ChatOpenAI client, so the test suite runs offline,
free, and fast. Tests that specifically need to validate real LLM
behavior belong in tests/integration/ (not included here) and should be
marked and skipped by default in CI.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List

import pytest
from langchain.schema import Document

# Make `src` importable when running `pytest` from the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ──────────────────────────────────────────────────────────────────────────────
# Fake LLM — deterministic, offline, no API calls
# ──────────────────────────────────────────────────────────────────────────────

class _FakeRunnableChain:
    """
    Minimal stand-in for a LangChain RunnableSequence, used only to support
    `prompt | fake_llm | StrOutputParser()` syntax in tests without
    depending on LangChain's actual RunnableSequence constructor (which
    has varied across versions).

    Each step's .invoke() output is passed as input to the next step.
    Real PromptTemplate / StrOutputParser objects ARE used in this chain
    (only the LLM step is faked), so .invoke() on those steps behaves
    exactly as it would in production — this class just wires the calls
    together.
    """

    def __init__(self, steps: list):
        self.steps = steps

    def invoke(self, value: Any) -> Any:
        for step in self.steps:
            value = step.invoke(value)
        return value

    def __or__(self, other) -> "_FakeRunnableChain":
        return _FakeRunnableChain(self.steps + [other])


class FakeLLM:
    """
    A minimal LangChain-Runnable-compatible stub LLM for unit tests.

    Returns canned responses based on simple substring matching against
    the prompt text, so tests can exercise QueryRewriter, the complexity
    classifier, etc. without any network access or API key.

    If no rule matches, returns a generic fallback string — tests that
    care about a specific response should add a rule rather than relying
    on the fallback.
    """

    def __init__(self, response_rules: dict[str, str] | None = None):
        """
        Args:
            response_rules: dict mapping a substring to match in the
                            (stringified) prompt -> the response to return
                            when matched. Checked in insertion order;
                            first match wins.
        """
        self.response_rules = response_rules or {}
        self.call_count = 0
        self.last_prompt: Any = None

    def invoke(self, prompt_value: Any, *args, **kwargs) -> "FakeAIMessage":
        self.call_count += 1
        self.last_prompt = prompt_value

        prompt_text = str(prompt_value)
        for substring, response in self.response_rules.items():
            if substring in prompt_text:
                return FakeAIMessage(response)

        return FakeAIMessage("FAKE_LLM_DEFAULT_RESPONSE")

    def __or__(self, other) -> "_FakeRunnableChain":
        """
        Support `prompt | fake_llm | StrOutputParser()` chain syntax used
        throughout src/ (e.g. QueryRewriter, AdaptiveRAG._answer_chain).

        Deliberately does NOT depend on langchain.schema.runnable.RunnableSequence
        internals (whose exact constructor signature varies across LangChain
        versions) — instead wraps composition in a minimal local class with
        just enough behavior (.invoke chaining left-to-right) for these tests.
        """
        return _FakeRunnableChain([self, other])


class FakeAIMessage:
    """
    Mimics the .content attribute LangChain chat model responses expose.

    Verified (via isolated logic test, not a real LangChain install):
    `prompt | fake_llm | StrOutputParser()` works correctly PROVIDED the
    real PromptTemplate's __or__ (LCEL piping) is used on the left-hand
    side — which it is in production, since self.prompt in QueryRewriter /
    LLMComplexityClassifier is always a real PromptTemplate, never faked.
    FakeLLM only needs to implement __or__ itself for the second pipe
    (fake_llm | StrOutputParser()), which _FakeRunnableChain handles.

    Remaining unverified (no network access to install langchain in this
    sandbox): whether a real StrOutputParser().invoke() duck-types on
    .content or does an isinstance(value, BaseMessage) check. If the
    latter, tests chaining through a REAL StrOutputParser() will fail
    even though FakeLLM's own logic is correct — worth confirming on
    your first real pytest run. If it fails, the fix is to have
    FakeLLM.invoke() return a plain string instead of a FakeAIMessage,
    and skip StrOutputParser in the fake chain entirely.
    """

    def __init__(self, content: str):
        self.content = content

    def __str__(self) -> str:
        return self.content


@pytest.fixture
def fake_llm() -> FakeLLM:
    """A FakeLLM with no rules configured — returns the default response
    for every prompt. Use fake_llm_factory if you need specific responses."""
    return FakeLLM()


@pytest.fixture
def fake_llm_factory():
    """
    Factory fixture for building a FakeLLM with custom response rules.

    Usage:
        def test_something(fake_llm_factory):
            llm = fake_llm_factory({"complexity": "simple"})
    """
    def _factory(response_rules: dict[str, str]) -> FakeLLM:
        return FakeLLM(response_rules)

    return _factory


# ──────────────────────────────────────────────────────────────────────────────
# Sample documents / corpus
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_documents() -> List[Document]:
    """A small, fixed set of Documents covering the Musk/Tesla/SpaceX/ISS/RAG
    facts used throughout the notebooks — keeps test expectations consistent
    with the example queries used in Notebooks 01-04."""
    return [
        Document(
            page_content=(
                "Elon Musk was born on June 28, 1971, in Pretoria, South Africa. "
                "He is the CEO of Tesla and SpaceX."
            ),
            metadata={"source": "musk_birth", "title": "musk_birth"},
        ),
        Document(
            page_content=(
                "Musk founded SpaceX in 2002 with the goal of reducing space "
                "transportation costs to enable the colonization of Mars."
            ),
            metadata={"source": "spacex_founding", "title": "spacex_founding"},
        ),
        Document(
            page_content=(
                "Tesla, Inc. is an American multinational automotive and clean "
                "energy company. Founded in 2003, Elon Musk became CEO in 2008."
            ),
            metadata={"source": "tesla_founding", "title": "tesla_founding"},
        ),
        Document(
            page_content=(
                "SpaceX sent its first astronauts to the International Space "
                "Station in 2020."
            ),
            metadata={"source": "spacex_iss", "title": "spacex_iss"},
        ),
    ]


@pytest.fixture
def sample_texts() -> List[str]:
    """Raw string versions of sample_documents, for testing loader functions."""
    return [
        "Elon Musk was born on June 28, 1971, in Pretoria, South Africa.",
        "Musk founded SpaceX in 2002 to reduce space transportation costs.",
        "Tesla, Inc. was founded in 2003 and produces electric vehicles.",
    ]


@pytest.fixture
def sample_pipeline_results() -> List[dict]:
    """Minimal RAGAS-shaped results for testing src/evaluation/ functions
    without needing a real RAGAS/LLM call."""
    return [
        {
            "question": "When was Elon Musk born?",
            "answer": "Elon Musk was born on June 28, 1971.",
            "contexts": ["Elon Musk was born on June 28, 1971, in Pretoria, South Africa."],
            "ground_truths": ["Elon Musk was born on June 28, 1971."],
        },
        {
            "question": "What does SpaceX aim to achieve?",
            "answer": "SpaceX aims to reduce space transportation costs to enable Mars colonization.",
            "contexts": ["Musk founded SpaceX in 2002 to reduce space transportation costs."],
            "ground_truths": ["SpaceX aims to reduce space transportation costs to enable the colonization of Mars."],
        },
    ]
