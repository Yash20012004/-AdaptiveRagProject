"""
src/retrieval/vector_store.py

FAISS vector store setup and querying utilities for AdaptiveRAG.

Wraps LangChain's FAISS integration with:
  - build / save / load helpers with consistent paths
  - a thin retriever wrapper so the rest of the codebase calls one
    function signature regardless of how the index was built
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from src.ingestion.embedder import get_embedding_model, DEFAULT_EMBEDDING_MODEL

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


DEFAULT_INDEX_PATH = "data/faiss_index"
DEFAULT_TOP_K = 5


def build_index(
    documents: List[Document],
    embedding_model: Optional[HuggingFaceEmbeddings] = None,
    save_path: Optional[str] = None,
) -> FAISS:
    """
    Build a FAISS vector store from a list of (chunked) Documents.

    Args:
        documents: list of chunked Document objects (output of
                   src.ingestion.chunker.chunk_documents)
        embedding_model: a HuggingFaceEmbeddings instance. If None, loads
                         the default model via get_embedding_model()
        save_path: if provided, persists the index to disk at this path
                   (creates parent directories as needed)

    Returns:
        A FAISS vector store ready for similarity search

    Raises:
        ValueError: if documents is empty
    """
    if not documents:
        raise ValueError("Cannot build a FAISS index from an empty document list")

    embedding_model = embedding_model or get_embedding_model(DEFAULT_EMBEDDING_MODEL)

    logger.info(f"Building FAISS index from {len(documents)} chunk(s)...")
    vector_store = FAISS.from_documents(documents=documents, embedding=embedding_model)
    logger.info(f"FAISS index built — {vector_store.index.ntotal} vector(s) indexed")

    if save_path:
        save_index(vector_store, save_path)

    return vector_store


def save_index(vector_store: FAISS, save_path: str) -> None:
    """
    Persist a FAISS vector store to disk.

    Args:
        vector_store: the FAISS vector store to save
        save_path: directory path to save the index files into
    """
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    vector_store.save_local(str(path))
    logger.info(f"FAISS index saved to: {save_path}")


def load_index(
    load_path: str = DEFAULT_INDEX_PATH,
    embedding_model: Optional[HuggingFaceEmbeddings] = None,
) -> FAISS:
    """
    Load a previously saved FAISS vector store from disk.

    Args:
        load_path: directory path where the index was saved
        embedding_model: must match the model used to build the index.
                         If None, loads the default model.

    Returns:
        The loaded FAISS vector store

    Raises:
        FileNotFoundError: if load_path does not exist
    """
    path = Path(load_path)
    if not path.exists():
        raise FileNotFoundError(
            f"FAISS index not found at: {load_path}. Build it first with build_index()."
        )

    embedding_model = embedding_model or get_embedding_model(DEFAULT_EMBEDDING_MODEL)

    vector_store = FAISS.load_local(
        str(path),
        embeddings=embedding_model,
        allow_dangerous_deserialization=True,  # safe — we control what's saved here
    )

    logger.info(f"FAISS index loaded from {load_path} — {vector_store.index.ntotal} vector(s)")
    return vector_store


def get_retriever(vector_store: FAISS, top_k: int = DEFAULT_TOP_K):
    """
    Build a LangChain retriever from a FAISS vector store.

    Args:
        vector_store: a FAISS vector store (from build_index or load_index)
        top_k: number of chunks to retrieve per query

    Returns:
        A LangChain retriever object with an .invoke(query) -> List[Document] interface
    """
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )


def similarity_search(
    vector_store: FAISS,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    with_scores: bool = False,
) -> List[Document]:
    """
    Run a similarity search against a FAISS vector store.

    Args:
        vector_store: a FAISS vector store
        query: the search query string
        top_k: number of results to return
        with_scores: if True, attaches similarity score to each Document's
                     metadata under the key 'similarity_score'

    Returns:
        List of top_k Document objects, ranked by similarity (descending)

    Raises:
        ValueError: if query is empty or whitespace-only
    """
    if not query or not query.strip():
        raise ValueError("Cannot run similarity search with an empty query")

    if with_scores:
        results = vector_store.similarity_search_with_score(query, k=top_k)
        docs = []
        for doc, score in results:
            # FAISS returns L2 distance by default — lower is better.
            # We store it as-is and let callers interpret based on index type.
            doc.metadata["similarity_score"] = float(score)
            docs.append(doc)
        return docs

    return vector_store.similarity_search(query, k=top_k)


def add_documents(vector_store: FAISS, documents: List[Document]) -> None:
    """
    Incrementally add new chunked Documents to an existing FAISS index.

    Args:
        vector_store: the FAISS vector store to update in-place
        documents: list of new chunked Document objects to add

    Raises:
        ValueError: if documents is empty
    """
    if not documents:
        raise ValueError("Cannot add an empty document list to the index")

    vector_store.add_documents(documents)
    logger.info(
        f"Added {len(documents)} document(s) to index — "
        f"now {vector_store.index.ntotal} total vector(s)"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.ingestion.loader import load_from_strings
    from src.ingestion.chunker import chunk_documents

    sample_texts = [
        "Elon Musk founded SpaceX in 2002 to reduce space transportation costs.",
        "Tesla, Inc. produces electric vehicles and was founded in 2003.",
        "The International Space Station has been continuously occupied since 2000.",
    ]
    docs = load_from_strings(sample_texts, sources=["spacex", "tesla", "iss"])
    chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=20)

    vs = build_index(chunks, save_path="/tmp/test_faiss_index")
    print(f"\nIndex built with {vs.index.ntotal} vectors")

    results = similarity_search(vs, "Who founded SpaceX?", top_k=2, with_scores=True)
    print("\nTop results for 'Who founded SpaceX?':")
    for r in results:
        print(f"  score={r.metadata['similarity_score']:.4f} | {r.page_content}")

    # Reload test
    vs_reloaded = load_index("/tmp/test_faiss_index")
    print(f"\nReloaded index has {vs_reloaded.index.ntotal} vectors — matches: "
          f"{vs_reloaded.index.ntotal == vs.index.ntotal}")
