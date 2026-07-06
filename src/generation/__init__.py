"""
src/generation

LLM initialization and prompt management for AdaptiveRAG.

Typical usage:

    from src.generation.llm_handler import get_llm
    from src.generation.prompt_templates import ANSWER_PROMPT, get_prompt

    llm = get_llm()  # reads provider/model from .env, defaults to OpenAI gpt-3.5-turbo

    answer_chain = ANSWER_PROMPT | llm
    # or look up a template dynamically:
    rewrite_prompt = get_prompt("rewrite")
"""

from src.generation.llm_handler import (
    get_llm,
    clear_llm_cache,
    DEFAULT_PROVIDER,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    SUPPORTED_PROVIDERS,
)
from src.generation.prompt_templates import (
    ANSWER_PROMPT,
    REWRITE_PROMPT,
    DECOMPOSE_PROMPT,
    REFINE_PROMPT,
    SYNTHESIS_PROMPT,
    CLASSIFY_PROMPT,
    PROMPT_REGISTRY,
    get_prompt,
)

__all__ = [
    "get_llm",
    "clear_llm_cache",
    "DEFAULT_PROVIDER",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "SUPPORTED_PROVIDERS",
    "ANSWER_PROMPT",
    "REWRITE_PROMPT",
    "DECOMPOSE_PROMPT",
    "REFINE_PROMPT",
    "SYNTHESIS_PROMPT",
    "CLASSIFY_PROMPT",
    "PROMPT_REGISTRY",
    "get_prompt",
]
