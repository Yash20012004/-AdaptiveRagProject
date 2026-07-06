"""
src/ingestion

Document ingestion pipeline for AdaptiveRAG: load → chunk → embed.

Typical usage:

    from src.ingestion.loader import load_directory
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.embedder import get_embedding_model
    from langchain_community.vectorstores import FAISS

    docs = load_directory("data/raw/")
    chunks = chunk_documents(docs)
    embedding_model = get_embedding_model()
    vector_store = FAISS.from_documents(chunks, embedding_model)
"""

from src.ingestion.loader import (
    load_text_file,
    load_pdf_file,
    load_directory,
    load_from_strings,
)
from src.ingestion.chunker import chunk_documents, chunk_stats
from src.ingestion.embedder import (
    get_embedding_model,
    embed_documents,
    embed_query,
)

__all__ = [
    "load_text_file",
    "load_pdf_file",
    "load_directory",
    "load_from_strings",
    "chunk_documents",
    "chunk_stats",
    "get_embedding_model",
    "embed_documents",
    "embed_query",
]
