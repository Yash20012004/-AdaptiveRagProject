"""
app/components/chat_ui.py

Chat interface components for the AdaptiveRAG Streamlit app.

Handles rendering the message history, the routing/debug expander (which
tier a query was routed to, sub-questions for multi-hop, retrieved
context, latency), and the chat input box. Kept separate from
app/streamlit_app.py so the main script only deals with wiring the
pipeline to the UI, not layout details.

Session state contract (set up by streamlit_app.py before these
functions are called):
    st.session_state.messages: list[dict] — chat history, each item is
        {"role": "user"|"assistant", "content": str, "debug": dict|None}
"""

from __future__ import annotations

from typing import Optional

import streamlit as st


TIER_EMOJI = {
    "simple": "🟢",
    "moderate": "🟡",
    "complex": "🔴",
}

TIER_LABEL = {
    "simple": "Simple — direct retrieval",
    "moderate": "Moderate — rewrite + re-rank",
    "complex": "Complex — multi-hop decomposition",
}


def init_chat_history() -> None:
    """
    Initialize st.session_state.messages if it doesn't already exist.

    Idempotent — safe to call on every script rerun (Streamlit reruns the
    whole script on each interaction), since it only sets the key if missing.
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_message_history() -> None:
    """
    Render all messages currently in st.session_state.messages, including
    the routing debug expander for assistant messages that have one.
    """
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("debug"):
                render_routing_debug(msg["debug"])


def render_routing_debug(debug_info: dict) -> None:
    """
    Render an expander showing routing decision details for one answer:
    which tier was chosen, latency, sub-questions (if multi-hop), and the
    retrieved context chunks.

    Args:
        debug_info: dict expected to contain:
            tier (str): 'simple', 'moderate', or 'complex'
            latency_seconds (float)
            sub_questions (list[str], optional): populated for complex tier
            contexts (list[str], optional): retrieved chunk texts
    """
    tier = debug_info.get("tier", "unknown")
    emoji = TIER_EMOJI.get(tier, "⚪")
    label = TIER_LABEL.get(tier, tier)
    latency = debug_info.get("latency_seconds", 0.0)

    with st.expander(f"{emoji} Routed to: **{label}** · {latency:.2f}s"):
        sub_questions = debug_info.get("sub_questions") or []
        if sub_questions:
            st.markdown("**Sub-questions (multi-hop decomposition):**")
            for i, sq in enumerate(sub_questions, 1):
                st.markdown(f"{i}. {sq}")
            st.markdown("---")

        contexts = debug_info.get("contexts") or []
        if contexts:
            st.markdown(f"**Retrieved context ({len(contexts)} chunk(s)):**")
            for i, ctx in enumerate(contexts, 1):
                preview = ctx if len(ctx) <= 300 else ctx[:300] + "..."
                st.markdown(f"`[{i}]` {preview}")
        else:
            st.caption("No context chunks recorded for this answer.")


def add_user_message(content: str) -> None:
    """
    Append a user message to the chat history.

    Args:
        content: the user's message text
    """
    st.session_state.messages.append({"role": "user", "content": content, "debug": None})


def add_assistant_message(content: str, debug_info: Optional[dict] = None) -> None:
    """
    Append an assistant message to the chat history, optionally with
    routing debug info to render alongside it.

    Args:
        content: the assistant's answer text
        debug_info: optional dict (see render_routing_debug for shape)
    """
    st.session_state.messages.append(
        {"role": "assistant", "content": content, "debug": debug_info}
    )


def render_chat_input(placeholder: str = "Ask a question about your documents...") -> Optional[str]:
    """
    Render the chat input box at the bottom of the page.

    Args:
        placeholder: placeholder text shown in the empty input box

    Returns:
        The submitted query string if the user just sent a message this
        run, otherwise None
    """
    return st.chat_input(placeholder)


def render_empty_state() -> None:
    """
    Render a friendly empty state with example questions when the chat
    history is empty — helps demo viewers (and examiners) understand what
    kinds of questions exercise each routing tier.
    """
    st.info(
        "👋 Ask a question to get started. Try these to see different "
        "routing tiers in action:\n\n"
        "- 🟢 **Simple:** \"When was Elon Musk born?\"\n"
        "- 🟡 **Moderate:** \"What does SpaceX aim to achieve?\"\n"
        "- 🔴 **Complex:** \"What is the relationship between Tesla and "
        "the person who founded SpaceX?\""
    )


def render_clear_button() -> bool:
    """
    Render a button to clear the chat history.

    Returns:
        True if the button was clicked this run (caller should clear
        st.session_state.messages and call st.rerun())
    """
    return st.button("🗑️ Clear chat", use_container_width=False)
