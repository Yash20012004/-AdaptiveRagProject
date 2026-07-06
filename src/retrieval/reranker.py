"""
src/retrieval/reranker.py

Cross-encoder re-ranking for AdaptiveRAG.

Bi-encoder retrieval (FAISS similarity search) is fast but coarse — it scores
query and document independently, then compares embeddings. A cross-encoder
scores the (query, document) pair jointly, capturing deeper semantic
interactions at the cost of speed. The standard pattern is therefore:

    1. Bi-encoder retrieves top-K candidates (fast, recall-oriented)
    2. Cross-encoder re-scores and re-orders those K candidates (slow but
       accurate, precision-oriented), keeping only the top-N

Model used: cross-encoder/ms-marco-MiniLM-L-6-v2 — trained on the MS MARCO
passage ranking task, a standard choice for this stage in RAG pipelines.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from langchain.schema import Document
from sentence_transformers import CrossEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Defaults (mirror configs/config.yaml — keep these in sync)
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Cache so repeated calls in the same process don't reload the model
_reranker_cache: dict[str, CrossEncoder] = {}


def get_reranker(model_name: str = DEFAULT_RERANKER_MODEL) -> CrossEncoder:
    """
    Load (or retrieve from cache) a cross-encoder re-ranking model.

    Args:
        model_name: HuggingFace cross-encoder model id

    Returns:
        A CrossEncoder instance ready to call .predict() on (query, passage) pairs
    """
    if model_name in _reranker_cache:
        logger.info(f"Using cached cross-encoder: {model_name}")
        return _reranker_cache[model_name]

    logger.info(f"Loading cross-encoder: {model_name}")
    model = CrossEncoder(model_name)
    _reranker_cache[model_name] = model
    logger.info(f"Cross-encoder ready: {model_name}")

    return model


# ──────────────────────────────────────────────────────────────────────────────
# Re-ranking
# ──────────────────────────────────────────────────────────────────────────────

def rerank_documents(
    query: str,
    documents: List[Document],
    top_n: int = 5,
    reranker: Optional[CrossEncoder] = None,
) -> List[Document]:
    """
    Re-rank a list of retrieved Documents against a query using a cross-encoder,
    returning the top-N most relevant.

    Args:
        query: the (typically rewritten) user query
        documents: candidate Documents from bi-encoder retrieval
        top_n: number of top documents to keep after re-ranking
        reranker: optional pre-loaded CrossEncoder. If None, loads the
                  default model.

    Returns:
        Up to top_n Documents, sorted by cross-encoder relevance score
        (descending). Each returned Document has its score attached at
        metadata['rerank_score'].

    Raises:
        ValueError: if query is empty or top_n is not positive
    """
    if not query or not query.strip():
        raise ValueError("Query string cannot be empty")
    if top_n <= 0:
        raise ValueError(f"top_n must be positive, got: {top_n}")

    if not documents:
        logger.warning("rerank_documents() called with an empty document list")
        return []

    reranker = reranker or get_reranker(DEFAULT_RERANKER_MODEL)

    pairs = [(query, doc.page_content) for doc in documents]
    scores = reranker.predict(pairs)

    scored_docs = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)

    reranked = []
    for score, doc in scored_docs[:top_n]:
        # Don't mutate the caller's original Document objects' metadata dict
        # in case the same Document list is reused elsewhere
        doc.metadata = {**doc.metadata, "rerank_score": round(float(score), 4)}
        reranked.append(doc)

    logger.info(
        f"Re-ranked {len(documents)} candidate(s) → kept top {len(reranked)} "
        f"for query: {query[:60]!r}"
    )

    return reranked


def rerank_with_threshold(
    query: str,
    documents: List[Document],
    min_score: float = 0.0,
    max_results: int = 10,
    reranker: Optional[CrossEncoder] = None,
) -> List[Document]:
    """
    Re-rank documents but filter out any below a minimum relevance score,
    instead of always keeping a fixed top-N. Useful when you'd rather return
    fewer, more confident chunks than pad out to a fixed count with weak matches.

    Args:
        query: the (typically rewritten) user query
        documents: candidate Documents from bi-encoder retrieval
        min_score: minimum cross-encoder score to keep a document. Note:
                   ms-marco-MiniLM scores are NOT bounded to [0,1] — inspect
                   typical score ranges for your corpus before setting this.
        max_results: hard cap on number of documents returned even if more
                     pass the threshold
        reranker: optional pre-loaded CrossEncoder. If None, loads the
                  default model.

    Returns:
        Documents scoring >= min_score, sorted descending, capped at max_results

    Raises:
        ValueError: if query is empty
    """
    if not query or not query.strip():
        raise ValueError("Query string cannot be empty")

    if not documents:
        return []

    reranker = reranker or get_reranker(DEFAULT_RERANKER_MODEL)

    pairs = [(query, doc.page_content) for doc in documents]
    scores = reranker.predict(pairs)

    scored_docs = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)

    filtered = []
    for score, doc in scored_docs:
        if float(score) < min_score:
            break  # sorted descending, so everything after this also fails
        if len(filtered) >= max_results:
            break
        doc.metadata = {**doc.metadata, "rerank_score": round(float(score), 4)}
        filtered.append(doc)

    logger.info(
        f"Threshold re-rank: {len(filtered)}/{len(documents)} document(s) "
        f"passed min_score={min_score}"
    )

    return filtered


# ──────────────────────────────────────────────────────────────────────────────
# Module self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from langchain.schema import Document

    query = "Who founded SpaceX and what is its mission?"

    candidate_docs = [
        Document(
            page_content="Elon Musk founded SpaceX in 2002 to reduce space "
                          "transportation costs and enable Mars colonization.",
            metadata={"source": "spacex_founding"},
        ),
        Document(
            page_content="Tesla produces electric vehicles and battery storage.",
            metadata={"source": "tesla_products"},
        ),
        Document(
            page_content="The International Space Station orbits Earth and "
                          "is occupied continuously since 2000.",
            metadata={"source": "iss_facts"},
        ),
    ]

    print(f"Query: {query!r}\n")
    print("Before re-ranking (original order):")
    for d in candidate_docs:
        print(f"  [{d.metadata['source']}] {d.page_content[:60]}...")

    reranked = rerank_documents(query, candidate_docs, top_n=3)

    print("\nAfter re-ranking:")
    for d in reranked:
        print(f"  score={d.metadata['rerank_score']:.4f} | [{d.metadata['source']}] "
              f"{d.page_content[:60]}...")
