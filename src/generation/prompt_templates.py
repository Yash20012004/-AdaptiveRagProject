"""
src/generation/prompt_templates.py

Centralized prompt templates for AdaptiveRAG.

Every prompt used across the project lives here as a single source of
truth, rather than being duplicated inline across notebooks and src/
modules. Other modules (src/retrieval/*, src/adaptive/*) should import
their templates from this file instead of redefining them, so a prompt
change only needs to happen in one place.

Note: src/retrieval/query_rewriter.py, src/retrieval/multihop.py, and
src/adaptive/complexity_classifier.py currently each define their own
copy of these templates inline (written before this module existed).
They are functionally identical to the ones below. If consolidating,
update those modules to import from here instead — listed as a cleanup
item in the README.
"""

from __future__ import annotations

from langchain.prompts import PromptTemplate


# ──────────────────────────────────────────────────────────────────────────────
# Answer generation (used by all three adaptive tiers)
# ──────────────────────────────────────────────────────────────────────────────

ANSWER_PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the \
provided context. If the answer is not in the context, say "I don't know based \
on the provided information."

Context:
{context}

Question: {question}

Answer:"""

ANSWER_PROMPT = PromptTemplate(
    input_variables=["context", "question"], template=ANSWER_PROMPT_TEMPLATE
)


# ──────────────────────────────────────────────────────────────────────────────
# Query rewriting (src/retrieval/query_rewriter.py)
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

REWRITE_PROMPT = PromptTemplate(
    input_variables=["question"], template=REWRITE_PROMPT_TEMPLATE
)


# ──────────────────────────────────────────────────────────────────────────────
# Query decomposition (src/retrieval/multihop.py)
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

DECOMPOSE_PROMPT = PromptTemplate(
    input_variables=["question", "max_hops"], template=DECOMPOSE_PROMPT_TEMPLATE
)


# ──────────────────────────────────────────────────────────────────────────────
# Hop refinement (src/retrieval/multihop.py)
# ──────────────────────────────────────────────────────────────────────────────

REFINE_PROMPT_TEMPLATE = """Given the context gathered so far, refine the following \
sub-question to be more specific if needed (e.g., replace a pronoun or vague \
reference with the actual entity name found in the context). If no refinement \
is needed, return the sub-question unchanged.

Context so far:
{accumulated_context}

Sub-question: {subquestion}

Refined sub-question (return ONLY the question):"""

REFINE_PROMPT = PromptTemplate(
    input_variables=["subquestion", "accumulated_context"], template=REFINE_PROMPT_TEMPLATE
)


# ──────────────────────────────────────────────────────────────────────────────
# Multi-hop answer synthesis (src/retrieval/multihop.py)
# ──────────────────────────────────────────────────────────────────────────────

SYNTHESIS_PROMPT_TEMPLATE = """You are a helpful assistant. The context below was gathered \
across multiple retrieval hops to answer a multi-part question. Synthesize a \
single, complete, well-reasoned answer using ONLY this context. If the answer \
isn't fully supported, say what is missing.

Context (organized by hop):
{context}

Original question: {question}

Final answer:"""

SYNTHESIS_PROMPT = PromptTemplate(
    input_variables=["question", "context"], template=SYNTHESIS_PROMPT_TEMPLATE
)


# ──────────────────────────────────────────────────────────────────────────────
# Complexity classification (src/adaptive/complexity_classifier.py)
# ──────────────────────────────────────────────────────────────────────────────

CLASSIFY_PROMPT_TEMPLATE = """Classify the complexity of the following question into exactly \
one category:

- simple   : asks for a single fact (date, name, definition) answerable from one short passage
- moderate : needs specific/precise retrieval but the answer lives in a single document
- complex  : requires connecting information across two or more different entities/documents (multi-hop reasoning)

Return ONLY one word: simple, moderate, or complex.

Question: {question}
Category:"""

CLASSIFY_PROMPT = PromptTemplate(
    input_variables=["question"], template=CLASSIFY_PROMPT_TEMPLATE
)


# ──────────────────────────────────────────────────────────────────────────────
# Registry — lets other code look up a template by name (e.g. for logging
# which prompt version produced a given answer, or for a future prompt
# versioning/experiment-tracking system)
# ──────────────────────────────────────────────────────────────────────────────

PROMPT_REGISTRY: dict[str, PromptTemplate] = {
    "answer": ANSWER_PROMPT,
    "rewrite": REWRITE_PROMPT,
    "decompose": DECOMPOSE_PROMPT,
    "refine": REFINE_PROMPT,
    "synthesis": SYNTHESIS_PROMPT,
    "classify": CLASSIFY_PROMPT,
}


def get_prompt(name: str) -> PromptTemplate:
    """
    Look up a prompt template by name.

    Args:
        name: one of 'answer', 'rewrite', 'decompose', 'refine',
              'synthesis', 'classify'

    Returns:
        The corresponding PromptTemplate

    Raises:
        KeyError: if name is not a registered prompt template
    """
    if name not in PROMPT_REGISTRY:
        raise KeyError(
            f"Unknown prompt template: {name!r}. "
            f"Available: {list(PROMPT_REGISTRY.keys())}"
        )
    return PROMPT_REGISTRY[name]


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Registered prompt templates:\n")
    for name, template in PROMPT_REGISTRY.items():
        print(f"[{name}] input_variables={template.input_variables}")

    # Sanity check formatting works
    filled = ANSWER_PROMPT.format(
        context="Elon Musk was born in 1971.", question="When was Elon Musk born?"
    )
    print("\n--- Example filled 'answer' prompt ---")
    print(filled)
