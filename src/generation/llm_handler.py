"""
src/generation/llm_handler.py

LLM initialization and provider switching for AdaptiveRAG.

Every other module in this project (query_rewriter, multihop,
complexity_classifier, strategy_selector) accepts a LangChain-compatible
`llm` object as a constructor argument rather than initializing its own —
this module is where that object actually gets created, so swapping
providers (OpenAI ↔ local Ollama) is a one-line change in one place.

Usage:
    from src.generation.llm_handler import get_llm

    llm = get_llm()                                   # uses .env defaults
    llm = get_llm(provider="ollama", model_name="llama3")  # explicit override
"""

from __future__ import annotations

import os
import logging
from typing import Optional

from langchain.schema.runnable import Runnable

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Defaults (mirror configs/config.yaml — keep these in sync)
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_PROVIDER = "ollama"
DEFAULT_OPENAI_MODEL = "gpt-3.5-turbo"
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
DEFAULT_TEMPERATURE = 0.0  # deterministic — important for reproducible RAGAS evaluation

SUPPORTED_PROVIDERS = ("openai", "ollama")

# Cache so repeated calls in the same process reuse one client instance
_llm_cache: dict[str, Runnable] = {}


def get_llm(
    provider: str = DEFAULT_PROVIDER,
    model_name: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    api_key: Optional[str] = None,
) -> Runnable:
    """
    Initialize (or retrieve from cache) a LangChain-compatible LLM client.

    Args:
        provider: 'openai' or 'ollama'
        model_name: model identifier. Defaults to 'gpt-3.5-turbo' for
                    openai or 'llama3' for ollama if not provided.
        temperature: sampling temperature. 0.0 (default) is recommended
                     for this project — RAGAS evaluation and routing
                     decisions should be reproducible across runs.
        api_key: OpenAI API key. If None, reads from the OPENAI_API_KEY
                 environment variable (loaded via python-dotenv .env file
                 in notebooks/scripts that call load_dotenv()). Ignored
                 for the 'ollama' provider.

    Returns:
        A LangChain Runnable (ChatOpenAI or Ollama instance) ready to be
        passed into QueryRewriter, MultiHopRetriever, AdaptiveRAG, etc.

    Raises:
        ValueError: if provider is not one of SUPPORTED_PROVIDERS, or if
                    provider='openai' and no API key is available
    """
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider: {provider!r}. Must be one of {SUPPORTED_PROVIDERS}"
        )

    if provider == "openai":
        model_name = model_name or DEFAULT_OPENAI_MODEL
    else:
        model_name = model_name or DEFAULT_OLLAMA_MODEL

    cache_key = f"{provider}_{model_name}_{temperature}"
    if cache_key in _llm_cache:
        logger.info(f"Using cached LLM client: {provider}/{model_name}")
        return _llm_cache[cache_key]

    if provider == "openai":
        llm = _build_openai_llm(model_name, temperature, api_key)
    else:
        llm = _build_ollama_llm(model_name, temperature)

    _llm_cache[cache_key] = llm
    logger.info(f"LLM ready: {provider}/{model_name} (temperature={temperature})")

    return llm


def _build_openai_llm(model_name: str, temperature: float, api_key: Optional[str]) -> Runnable:
    """
    Build a ChatOpenAI client.

    Raises:
        ValueError: if no API key is found in the argument or environment
    """
    from langchain_openai import ChatOpenAI

    resolved_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_key:
        raise ValueError(
            "No OpenAI API key found. Either pass api_key= explicitly, or "
            "set OPENAI_API_KEY in your .env file / environment variables."
        )

    return ChatOpenAI(model=model_name, temperature=temperature, openai_api_key=resolved_key)


def _build_ollama_llm(model_name: str, temperature: float) -> Runnable:
    """
    Build a local Ollama client.

    Note: requires `ollama serve` running locally and the model already
    pulled (e.g. `ollama pull llama3`). This function does not verify
    Ollama is reachable — connection errors will surface on first .invoke()
    call, not here.
    """
    from langchain_community.llms import Ollama

    return Ollama(model=model_name, temperature=temperature)


def clear_llm_cache() -> None:
    """
    Clear the cached LLM client instances. Useful in tests or notebooks
    where you want to force a fresh client (e.g. after rotating an API key).
    """
    _llm_cache.clear()
    logger.info("LLM client cache cleared")


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    if os.getenv("OPENAI_API_KEY"):
        llm = get_llm(provider="openai")
        response = llm.invoke("Say 'AdaptiveRAG LLM handler works' and nothing else.")
        print(f"OpenAI response: {response.content if hasattr(response, 'content') else response}")
    else:
        print("OPENAI_API_KEY not set — skipping OpenAI test")

    print(
        "\nTo test Ollama: ensure `ollama serve` is running and a model is "
        "pulled, then run:\n"
        "    llm = get_llm(provider='ollama', model_name='llama3')\n"
        "    print(llm.invoke('hello').content)"
    )
