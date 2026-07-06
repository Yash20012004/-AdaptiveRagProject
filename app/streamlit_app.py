"""
app/streamlit_app.py

Main Streamlit frontend for AdaptiveRAG.

Wires together:
    - src/ingestion/  (load + chunk + embed the demo corpus)
    - src/retrieval/   (FAISS index)
    - src/generation/  (LLM client)
    - src/adaptive/    (the actual AdaptiveRAG router)
    - app/components/  (sidebar settings + chat UI)

Run with:
    streamlit run app/streamlit_app.py

Requires a .env file in the project root with OPENAI_API_KEY set (if
using the OpenAI provider), or a local Ollama server running (if using
the Ollama provider).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import traceback

import streamlit as st
from dotenv import load_dotenv

# Make `src` and `app` importable when run via `streamlit run app/streamlit_app.py`
# from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.loader import load_from_strings
from src.ingestion.chunker import chunk_documents
from src.retrieval.vector_store import build_index, get_retriever
from src.generation.llm_handler import get_llm
from src.adaptive.strategy_selector import AdaptiveRAG

from app.components.sidebar import render_sidebar, render_corpus_uploader
from app.components.chat_ui import (
    init_chat_history,
    render_message_history,
    render_routing_debug,
    add_user_message,
    add_assistant_message,
    render_chat_input,
    render_empty_state,
    render_clear_button,
)

load_dotenv()


# ──────────────────────────────────────────────────────────────────────────────
# Demo corpus — replace with src.ingestion.loader.load_directory("data/raw/")
# to point this at a real document set instead of the built-in demo facts.
# ──────────────────────────────────────────────────────────────────────────────

DEMO_CORPUS = [
    (
        "musk_birth",
        "Elon Musk was born on June 28, 1971, in Pretoria, South Africa. "
        "He is the CEO of Tesla and SpaceX.",
    ),
    (
        "spacex_founding",
        "Musk founded SpaceX in 2002 with the goal of reducing space "
        "transportation costs to enable the colonization of Mars.",
    ),
    (
        "spacex_rockets",
        "SpaceX has developed the Falcon 1, Falcon 9, and Falcon Heavy "
        "launch vehicles. In 2020, SpaceX became the first private company "
        "to send astronauts to the International Space Station.",
    ),
    (
        "tesla_founding",
        "Tesla, Inc. is an American multinational automotive and clean "
        "energy company. Founded in 2003 by Martin Eberhard and Marc "
        "Tarpenning, Elon Musk joined as chairman of the board in 2004 "
        "and became CEO in 2008.",
    ),
    (
        "tesla_products",
        "Tesla produces electric vehicles, battery energy storage, and "
        "solar panels.",
    ),
    (
        "iss_facts",
        "The International Space Station (ISS) is a modular space station "
        "in low Earth orbit. It is a multinational collaborative project "
        "between NASA, Roscosmos, JAXA, ESA, and CSA. The station has been "
        "continuously occupied since November 2000.",
    ),
    (
        "rag_intro",
        "Retrieval-Augmented Generation (RAG) is a technique that combines "
        "information retrieval with text generation. It was introduced by "
        "Lewis et al. in 2020. RAG retrieves relevant documents from a "
        "knowledge base and uses them to ground LLM responses, reducing "
        "hallucinations significantly.",
    ),
]


# ──────────────────────────────────────────────────────────────────────────────
# Cached pipeline construction
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Building knowledge base index...")
def get_vector_store(extra_texts_tuple: tuple[str, ...] = ()):
    """
    Build (and cache) the FAISS vector store from the demo corpus plus any
    extra uploaded texts.

    Cached with st.cache_resource so the index is only rebuilt when the
    set of extra texts actually changes (Streamlit reruns the whole script
    on every interaction, so this cache is what prevents re-embedding the
    corpus on every chat message).

    Args:
        extra_texts_tuple: tuple (must be hashable for caching) of extra
                            raw text documents uploaded at runtime

    Returns:
        A FAISS vector store
    """
    sources = [name for name, _ in DEMO_CORPUS]
    texts = [text for _, text in DEMO_CORPUS]

    if extra_texts_tuple:
        texts.extend(extra_texts_tuple)
        sources.extend([f"uploaded_{i}" for i in range(len(extra_texts_tuple))])

    docs = load_from_strings(texts, sources=sources)
    chunks = chunk_documents(docs, chunk_size=300, chunk_overlap=40)
    return build_index(chunks)


@st.cache_resource(show_spinner="Initializing AdaptiveRAG pipeline...")
def get_adaptive_rag(
    llm_provider: str,
    llm_model: str,
    use_heuristic_classifier: bool,
    top_k_simple: int,
    top_k_rerank: int,
    max_hops: int,
    top_k_per_hop: int,
    extra_texts_tuple: tuple[str, ...],
) -> AdaptiveRAG:
    """
    Construct (and cache) the full AdaptiveRAG pipeline for the current
    settings. Cached so changing an unrelated widget doesn't force a
    full re-init of the LLM client, reranker, and vector store.

    All arguments must be hashable (hence the tuple for extra texts) since
    st.cache_resource keys its cache on the function's arguments.

    Returns:
        A ready-to-use AdaptiveRAG instance
    """
    llm = get_llm(provider=llm_provider, model_name=llm_model)
    vector_store = get_vector_store(extra_texts_tuple)
    retriever = get_retriever(vector_store, top_k=max(top_k_simple, top_k_rerank, 10))

    return AdaptiveRAG(
        llm=llm,
        retriever=retriever,
        use_heuristic_classifier=use_heuristic_classifier,
        top_k_simple=top_k_simple,
        top_k_rerank=top_k_rerank,
        max_hops=max_hops,
        top_k_per_hop=top_k_per_hop,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Page setup
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AdaptiveRAG",
    page_icon="🧭",
    layout="wide",
)

st.title("🧭 AdaptiveRAG")
st.caption(
    "Query-aware Retrieval-Augmented Generation with adaptive complexity "
    "routing, query rewriting, cross-encoder re-ranking, and multi-hop "
    "reasoning."
)

settings = render_sidebar()

extra_texts = render_corpus_uploader()
extra_texts_tuple = tuple(extra_texts) if extra_texts else ()

# ── Validate prerequisites before building the pipeline ──────────────────────
if settings["llm_provider"] == "openai" and not os.getenv("OPENAI_API_KEY"):
    st.error(
        "⚠️ `OPENAI_API_KEY` not found. Add it to a `.env` file in the "
        "project root, or switch to the Ollama provider in the sidebar."
    )
    st.stop()

try:
    adaptive_rag = get_adaptive_rag(
        llm_provider=settings["llm_provider"],
        llm_model=settings["llm_model"],
        use_heuristic_classifier=settings["use_heuristic_classifier"],
        top_k_simple=settings["top_k_simple"],
        top_k_rerank=settings["top_k_rerank"],
        max_hops=settings["max_hops"],
        top_k_per_hop=settings["top_k_per_hop"],
        extra_texts_tuple=extra_texts_tuple,
    )
except Exception:

    st.exception(traceback.format_exc())

    raise
# except Exception as e:
#     st.error(f"⚠️ Failed to initialize AdaptiveRAG pipeline: {e}")
#     if settings["llm_provider"] == "ollama":
#         st.info("Make sure `ollama serve` is running and the model is pulled.")
#     st.stop()


# ──────────────────────────────────────────────────────────────────────────────
# Chat interface
# ──────────────────────────────────────────────────────────────────────────────

init_chat_history()

col1, col2 = st.columns([6, 1])
with col2:
    if render_clear_button():
        st.session_state.messages = []
        st.rerun()

if not st.session_state.messages:
    render_empty_state()

render_message_history()

user_query = render_chat_input()

if user_query:
    add_user_message(user_query)
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Routing and retrieving..."):
            try:
                result = adaptive_rag.run(user_query, verbose=False)
            except Exception as e:
                error_msg = f"⚠️ Something went wrong while answering: {e}"
                st.markdown(error_msg)
                add_assistant_message(error_msg)
                st.stop()

        st.markdown(result.answer)

        debug_info = None
        if settings["show_routing_debug"]:
            debug_info = {
                "tier": result.tier.value,
                "latency_seconds": result.latency_seconds,
                "sub_questions": result.sub_questions,
                "contexts": result.contexts,
            }
            render_routing_debug(debug_info)

        add_assistant_message(result.answer, debug_info)
