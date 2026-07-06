"""
src/ingestion/embedder.py

Embedding generation utilities for AdaptiveRAG.

Wraps HuggingFace sentence-transformers via LangChain's embedding interface
so the rest of the codebase (retrieval, evaluation) never has to know which
embedding model is in use — just call get_embedding_model() and pass the
result to FAISS/ChromaDB.

Default model: sentence-transformers/all-MiniLM-L6-v2
  - 384-dim, fast on CPU, good general-purpose semantic similarity
  - Swap to a larger model (e.g. all-mpnet-base-v2) for better quality
    at the cost of speed — change EMBEDDING_MODEL or pass model_name explicitly
"""

from __future__ import annotations

import logging
from typing import List, Optional

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Defaults (mirror configs/config.yaml — keep these in sync)
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Cache so repeated calls in the same process don't reload the model
_model_cache: dict[str, HuggingFaceEmbeddings] = {}


def get_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str = "cpu",
    normalize: bool = True,
) -> HuggingFaceEmbeddings:
    """
    Load (or retrieve from cache) a HuggingFace sentence-transformer embedding
    model wrapped for LangChain compatibility.

    Args:
        model_name: HuggingFace model id, e.g. 'sentence-transformers/all-MiniLM-L6-v2'
        device: 'cpu' or 'cuda' — use 'cuda' if a GPU is available for speed
        normalize: whether to L2-normalize embeddings (recommended — makes
                   cosine similarity equivalent to dot product, which FAISS
                   uses internally for IndexFlatIP)

    Returns:
        A HuggingFaceEmbeddings instance ready to pass to FAISS.from_documents()
        or Chroma.from_documents()
    """
    cache_key = f"{model_name}_{device}_{normalize}"

    if cache_key in _model_cache:
        logger.info(f"Using cached embedding model: {model_name}")
        return _model_cache[cache_key]

    logger.info(f"Loading embedding model: {model_name} (device={device})")

    embedding_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": normalize},
    )

    _model_cache[cache_key] = embedding_model
    logger.info(f"Embedding model ready: {model_name}")

    return embedding_model


def embed_documents(
    documents: List[Document],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str = "cpu",
) -> List[List[float]]:
    """
    Generate embeddings for a list of chunked Documents.

    Note: in most pipelines you won't call this directly — FAISS.from_documents()
    handles embedding internally. This function is useful for inspection,
    debugging, or building a custom vector store.

    Args:
        documents: list of (chunked) Document objects
        model_name: HuggingFace embedding model id
        device: 'cpu' or 'cuda'

    Returns:
        List of embedding vectors (one per document), same order as input

    Raises:
        ValueError: if documents is empty
    """
    if not documents:
        raise ValueError("Cannot embed an empty document list")

    model = get_embedding_model(model_name, device=device)
    texts = [doc.page_content for doc in documents]

    embeddings = model.embed_documents(texts)

    logger.info(
        f"Generated {len(embeddings)} embedding(s), "
        f"dimension={len(embeddings[0]) if embeddings else 0}"
    )

    return embeddings


def embed_query(
    query: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str = "cpu",
) -> List[float]:
    """
    Generate an embedding for a single query string.

    Args:
        query: the user query text
        model_name: HuggingFace embedding model id
        device: 'cpu' or 'cuda'

    Returns:
        Embedding vector for the query

    Raises:
        ValueError: if query is empty or whitespace-only
    """
    if not query or not query.strip():
        raise ValueError("Cannot embed an empty query string")

    model = get_embedding_model(model_name, device=device)
    return model.embed_query(query)


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.ingestion.loader import load_from_strings

    docs = load_from_strings(
        ["Elon Musk founded SpaceX in 2002.", "Tesla makes electric vehicles."],
        sources=["spacex", "tesla"],
    )

    embeddings = embed_documents(docs)
    print(f"Embedded {len(embeddings)} documents, dim={len(embeddings[0])}")

    query_vec = embed_query("Who founded SpaceX?")
    print(f"Query embedding dim={len(query_vec)}")

    # Sanity check: cosine similarity between query and each doc
    import numpy as np

    def cosine_sim(a, b):
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    for doc, emb in zip(docs, embeddings):
        sim = cosine_sim(query_vec, emb)
        print(f"  sim={sim:.4f} | {doc.page_content}")
