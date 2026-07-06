"""
app/components/sidebar.py

Sidebar settings panel for the AdaptiveRAG Streamlit app.

Lets the user pick the LLM provider/model, toggle between the LLM and
heuristic complexity classifier, and adjust retrieval parameters (top-k,
max hops) without touching code .

This module returns a plain dict of settings; app/streamlit_app.py is
responsible for actually constructing the AdaptiveRAG instance from it.
Keeping settings construction separate from pipeline construction means
the sidebar can be unit-tested (or even swapped out) without touching
the AdaptiveRAG wiring.
"""

from __future__ import annotations

import streamlit as st
from pypdf import PdfReader

from io import BytesIO

def render_sidebar() -> dict:
    """
    Render the sidebar settings panel and return the selected configuration.

    Returns:
        Dict with keys:
            llm_provider (str): 'openai' or 'ollama'
            llm_model (str): model name for the selected provider
            use_heuristic_classifier (bool): whether to skip the LLM
                classifier in favor of the fast rule-based one
            top_k_simple (int): chunks retrieved for the SIMPLE tier
            top_k_rerank (int): chunks kept after re-ranking for MODERATE
            max_hops (int): max sub-questions for the COMPLEX tier
            top_k_per_hop (int): chunks kept per hop in the COMPLEX tier
            show_routing_debug (bool): whether to display routing/tier
                                       info and per-hop traces in the chat UI
    """
    with st.sidebar:
        st.title("⚙️ AdaptiveRAG Settings")
        st.caption("Adjust pipeline behavior without touching code.")

        st.divider()

        # ── LLM Provider ─────────────────────────────────────────────────
        st.subheader("🤖 Language Model")
        llm_provider = st.selectbox(
            "Provider",
            options=["openai", "ollama"],
            index=0,
            help="OpenAI requires OPENAI_API_KEY in your .env file. "
            "Ollama requires `ollama serve` running locally.",
        )

        if llm_provider == "openai":
            llm_model = st.selectbox(
                "Model",
                options=["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo"],
                index=0,
            )
        else:
            llm_model = st.selectbox(
                "Model",
                options=["llama3", "mistral", "llama3.1:8b"],
                index=0,
                help="Model must already be pulled locally via `ollama pull <model>`.",
            )

        st.divider()

        # ── Routing ──────────────────────────────────────────────────────
        st.subheader("🧭 Adaptive Routing")
        use_heuristic_classifier = st.toggle(
            "Use heuristic classifier (no LLM call)",
            value=False,
            help="Faster, zero extra LLM latency, but less accurate than "
            "the prompted LLM classifier — useful for comparing the two "
            "side-by-side.",
        )
        show_routing_debug = st.toggle(
            "Show routing details",
            value=True,
            help="Display which tier each query was routed to, plus "
            "sub-questions for multi-hop queries.",
        )

        st.divider()

        # ── Retrieval Parameters ─────────────────────────────────────────
        st.subheader("🔍 Retrieval Parameters")

        top_k_simple = st.slider(
            "Top-K (Simple tier)",
            min_value=1,
            max_value=10,
            value=5,
            help="Number of chunks retrieved for simple fact-lookup queries.",
        )
        top_k_rerank = st.slider(
            "Top-K after re-ranking (Moderate tier)",
            min_value=1,
            max_value=10,
            value=5,
            help="Number of chunks kept after cross-encoder re-ranking.",
        )

        st.markdown("**Multi-hop settings (Complex tier)**")
        max_hops = st.slider(
            "Max hops",
            min_value=1,
            max_value=5,
            value=3,
            help="Maximum number of sub-questions the decomposer can create.",
        )
        top_k_per_hop = st.slider(
            "Top-K per hop",
            min_value=1,
            max_value=5,
            value=3,
            help="Number of chunks kept per hop in multi-hop retrieval.",
        )

        st.divider()
        st.caption("AdaptiveRAG — Minor Project Demo")

    return {
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "use_heuristic_classifier": use_heuristic_classifier,
        "top_k_simple": top_k_simple,
        "top_k_rerank": top_k_rerank,
        "max_hops": max_hops,
        "top_k_per_hop": top_k_per_hop,
        "show_routing_debug": show_routing_debug,
    }


def extract_pdf_text(file) -> str:

    """Extract text from an uploaded PDF."""

    reader = PdfReader(BytesIO(file.read()))

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:

            text += page_text + "\n"

    return text

def render_corpus_uploader() -> list[str] | None:

    """

    Upload .txt and .pdf documents and return their extracted text.

    """

    uploaded_files = st.file_uploader(

        "Upload documents to the knowledge base",

        type=["txt", "pdf"],

        accept_multiple_files=True,

        help="Upload TXT or PDF files. They will be indexed automatically.",

    )

    if not uploaded_files:

        return None

    texts = []

    for file in uploaded_files:

        try:

            if file.type == "text/plain" or file.name.endswith(".txt"):

                texts.append(file.read().decode("utf-8"))

            elif file.type == "application/pdf" or file.name.endswith(".pdf"):

                pdf_text = extract_pdf_text(file)

                if pdf_text.strip():

                    texts.append(pdf_text)

                else:

                    st.warning(f"{file.name} contains no extractable text.")

        except UnicodeDecodeError:

            st.warning(f"Skipped {file.name}: could not decode as UTF-8.")

        except Exception as e:

            st.warning(f"Could not process {file.name}: {e}")

    return texts or None