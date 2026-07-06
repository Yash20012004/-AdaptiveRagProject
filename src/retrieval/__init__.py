"""
src/retrieval

Retrieval pipeline components for AdaptiveRAG: vector store, query
rewriting, cross-encoder re-ranking, and multi-hop retrieval.

Typical usage:

    from src.retrieval.vector_store import build_index, get_retriever
    from src.retrieval.query_rewriter import QueryRewriter
    from src.retrieval.reranker import rerank_documents
    from src.retrieval.multihop import MultiHopRetriever

    vector_store = build_index(chunks, save_path="data/faiss_index")
    retriever = get_retriever(vector_store, top_k=10)

    rewriter = QueryRewriter(llm)
    rewritten_query = rewriter.rewrite(question)

    docs = retriever.invoke(rewritten_query)
    top_docs = rerank_documents(rewritten_query, docs, top_n=5)

    # Or, for compositional multi-hop questions:
    mh = MultiHopRetriever(llm, retriever, max_hops=3)
    result = mh.run(question)
"""

from src.retrieval.vector_store import (
    build_index,
    save_index,
    load_index,
    get_retriever,
    similarity_search,
    add_documents,
)
from src.retrieval.query_rewriter import QueryRewriter, build_rewrite_prompt
from src.retrieval.reranker import (
    get_reranker,
    rerank_documents,
    rerank_with_threshold,
    DEFAULT_RERANKER_MODEL,
)
from src.retrieval.multihop import MultiHopRetriever, MultiHopResult

__all__ = [
    "build_index",
    "save_index",
    "load_index",
    "get_retriever",
    "similarity_search",
    "add_documents",
    "QueryRewriter",
    "build_rewrite_prompt",
    "get_reranker",
    "rerank_documents",
    "rerank_with_threshold",
    "DEFAULT_RERANKER_MODEL",
    "MultiHopRetriever",
    "MultiHopResult",
]
