"""
src/ingestion/loader.py

Document loading utilities for AdaptiveRAG.

Supports loading documents from:
- Plain text files (.txt)
- PDF files (.pdf)
- A directory of mixed files
- A list of raw strings (for quick testing / notebooks)

All loaders return a list of langchain.schema.Document objects with
consistent metadata (source, title) so downstream chunking/embedding
code never needs to know which loader produced a document.
"""

from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import List, Optional

from langchain.schema import Document
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    DirectoryLoader,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Single-file loaders
# ──────────────────────────────────────────────────────────────────────────────

def load_text_file(file_path: str) -> List[Document]:
    """
    Load a single .txt file into a list of Document objects.

    Args:
        file_path: path to a .txt file

    Returns:
        List of Document objects (usually length 1, but TextLoader can
        sometimes return multiple depending on encoding handling)

    Raises:
        FileNotFoundError: if file_path does not exist
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {file_path}")

    loader = TextLoader(str(path), encoding="utf-8")
    docs = loader.load()

    for doc in docs:
        doc.metadata["source"] = path.stem
        doc.metadata["title"] = path.stem
        doc.metadata["file_type"] = "txt"

    logger.info(f"Loaded text file: {path.name} ({len(docs)} document(s))")
    return docs


def load_pdf_file(file_path: str) -> List[Document]:
    """
    Load a single .pdf file into a list of Document objects, one per page.

    Args:
        file_path: path to a .pdf file

    Returns:
        List of Document objects, one per PDF page, with page numbers
        in metadata

    Raises:
        FileNotFoundError: if file_path does not exist
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    loader = PyPDFLoader(str(path))
    docs = loader.load()

    for i, doc in enumerate(docs):
        doc.metadata["source"] = path.stem
        doc.metadata["title"] = path.stem
        doc.metadata["file_type"] = "pdf"
        doc.metadata["page"] = doc.metadata.get("page", i)

    logger.info(f"Loaded PDF file: {path.name} ({len(docs)} page(s))")
    return docs


# ──────────────────────────────────────────────────────────────────────────────
# Directory loader
# ──────────────────────────────────────────────────────────────────────────────

def load_directory(
    dir_path: str,
    file_types: Optional[List[str]] = None,
    recursive: bool = True,
) -> List[Document]:
    """
    Load all supported files in a directory into Document objects.

    Args:
        dir_path: path to the directory containing source documents
        file_types: list of extensions to include, e.g. ['.txt', '.pdf'].
                    Defaults to both if None.
        recursive: whether to search subdirectories

    Returns:
        Combined list of Document objects from every matched file

    Raises:
        FileNotFoundError: if dir_path does not exist or is not a directory
    """
    path = Path(dir_path)
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"Directory not found: {dir_path}")

    file_types = file_types or [".txt", ".pdf"]
    all_docs: List[Document] = []

    glob_pattern = "**/*" if recursive else "*"

    for file_path in path.glob(glob_pattern):
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()

        try:
            if suffix == ".txt" and ".txt" in file_types:
                all_docs.extend(load_text_file(str(file_path)))
            elif suffix == ".pdf" and ".pdf" in file_types:
                all_docs.extend(load_pdf_file(str(file_path)))
        except Exception as e:
            logger.warning(f"Skipping {file_path.name} due to error: {e}")
            continue

    logger.info(
        f"Loaded directory: {dir_path} → {len(all_docs)} total document(s) "
        f"from file types {file_types}"
    )
    return all_docs


# ──────────────────────────────────────────────────────────────────────────────
# Quick-start loader for raw strings (useful in notebooks / unit tests)
# ──────────────────────────────────────────────────────────────────────────────

def load_from_strings(
    texts: List[str],
    sources: Optional[List[str]] = None,
) -> List[Document]:
    """
    Wrap a list of raw strings into Document objects.

    Useful for quick experimentation without needing real files on disk.

    Args:
        texts: list of raw text strings
        sources: optional list of source labels, same length as texts.
                 If None, sources are auto-generated as "doc_0", "doc_1", ...

    Returns:
        List of Document objects

    Raises:
        ValueError: if sources is provided but length doesn't match texts
    """
    if sources is not None and len(sources) != len(texts):
        raise ValueError(
            f"sources length ({len(sources)}) must match texts length ({len(texts)})"
        )

    docs = []
    for i, text in enumerate(texts):
        source = sources[i] if sources else f"doc_{i}"
        docs.append(
            Document(
                page_content=text,
                metadata={"source": source, "title": source, "file_type": "string"},
            )
        )

    logger.info(f"Wrapped {len(docs)} raw string(s) into Document objects")
    return docs


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Quick smoke test using in-memory strings — no files needed
    sample_texts = [
        "Elon Musk was born on June 28, 1971, in Pretoria, South Africa.",
        "Tesla, Inc. is an American electric vehicle and clean energy company.",
    ]
    docs = load_from_strings(sample_texts, sources=["elon_musk", "tesla"])
    for d in docs:
        print(f"- [{d.metadata['source']}] {d.page_content[:60]}...")
