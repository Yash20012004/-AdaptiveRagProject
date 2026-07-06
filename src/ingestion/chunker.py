"""
src/ingestion/chunker.py

Text chunking utilities for AdaptiveRAG.

Wraps LangChain's RecursiveCharacterTextSplitter with sane defaults and
adds chunk-level metadata (chunk_id, chunk_index, parent_source) so every
chunk can be traced back to its origin document — important for citing
sources in the final answer and for debugging retrieval quality.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Defaults (mirror configs/config.yaml — keep these in sync)
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def chunk_documents(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: Optional[List[str]] = None,
) -> List[Document]:
    """
    Split a list of Documents into smaller chunks suitable for embedding.

    Args:
        documents: list of Document objects to split (typically the output
                   of src.ingestion.loader functions)
        chunk_size: target chunk length in characters
        chunk_overlap: number of overlapping characters between consecutive
                       chunks, to preserve context across chunk boundaries
        separators: ordered list of separators to try when splitting,
                    from coarsest (paragraph) to finest (character)

    Returns:
        List of chunked Document objects, each carrying:
          - all original metadata from its parent document
          - chunk_index: position of this chunk within its parent document
          - chunk_id: globally unique id, "<source>_chunk_<index>"

    Raises:
        ValueError: if chunk_overlap >= chunk_size (would cause infinite
                    splitting or duplicate content)
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size})"
        )

    if not documents:
        logger.warning("chunk_documents() called with an empty document list")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=separators or DEFAULT_SEPARATORS,
    )

    chunks = splitter.split_documents(documents)

    # Add chunk-level metadata for traceability
    source_counters: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        idx = source_counters.get(source, 0)
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["chunk_id"] = f"{source}_chunk_{idx}"
        source_counters[source] = idx + 1

    avg_len = sum(len(c.page_content) for c in chunks) / len(chunks)
    logger.info(
        f"Chunked {len(documents)} document(s) → {len(chunks)} chunk(s) "
        f"(avg length: {avg_len:.0f} chars, chunk_size={chunk_size}, "
        f"overlap={chunk_overlap})"
    )

    return chunks


def chunk_stats(chunks: List[Document]) -> dict:
    """
    Compute basic statistics about a list of chunks. Useful for sanity-checking
    chunking parameters before building the vector index.

    Args:
        chunks: list of chunked Document objects

    Returns:
        dict with count, min/max/avg chunk length, and number of unique
        source documents represented
    """
    if not chunks:
        return {"count": 0, "min_len": 0, "max_len": 0, "avg_len": 0, "unique_sources": 0}

    lengths = [len(c.page_content) for c in chunks]
    sources = {c.metadata.get("source", "unknown") for c in chunks}

    return {
        "count": len(chunks),
        "min_len": min(lengths),
        "max_len": max(lengths),
        "avg_len": round(sum(lengths) / len(lengths), 1),
        "unique_sources": len(sources),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.ingestion.loader import load_from_strings

    sample_text = (
        "Elon Musk was born on June 28, 1971, in Pretoria, South Africa. "
        "He is the CEO of Tesla and SpaceX. Musk founded SpaceX in 2002 "
        "with the goal of reducing space transportation costs to enable "
        "the colonization of Mars. SpaceX has developed the Falcon 1, "
        "Falcon 9, and Falcon Heavy launch vehicles."
    )

    docs = load_from_strings([sample_text], sources=["spacex_demo"])
    chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=20)

    print(f"Generated {len(chunks)} chunks:\n")
    for c in chunks:
        print(f"[{c.metadata['chunk_id']}] {c.page_content}")
        print()

    print("Stats:", chunk_stats(chunks))
