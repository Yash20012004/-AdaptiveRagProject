"""
app/components

UI components for the AdaptiveRAG Streamlit app, kept separate from
app/streamlit_app.py so layout/widget code doesn't get tangled up with
pipeline-construction code.
"""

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

__all__ = [
    "render_sidebar",
    "render_corpus_uploader",
    "init_chat_history",
    "render_message_history",
    "render_routing_debug",
    "add_user_message",
    "add_assistant_message",
    "render_chat_input",
    "render_empty_state",
    "render_clear_button",
]
