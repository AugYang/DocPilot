"""Unified construction of dense, BM25, hybrid, and reranked retrievers."""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.documents import Document

from .bm25_retriever import BM25Retriever
from .hybrid_retriever import HybridRetriever
from .reranker import LexicalOverlapReranker, RerankingRetriever


def build_retriever(
    mode: str,
    *,
    dense_retriever: Any | None = None,
    corpus_documents: Sequence[Document] = (),
    candidate_k: int = 20,
    final_k: int = 5,
    rrf_k: int = 60,
    reranker: Any | None = None,
) -> Any:
    """Build a retriever using injected resources, keeping tests fully offline."""
    if mode not in {"dense", "bm25", "hybrid", "dense_rerank", "hybrid_rerank"}:
        raise ValueError(f"unsupported retrieval mode: {mode}")
    if min(candidate_k, final_k) <= 0 or final_k > candidate_k:
        raise ValueError("Require 0 < final_k <= candidate_k")
    bm25 = BM25Retriever(corpus_documents, top_k=candidate_k)
    if mode == "bm25":
        bm25.top_k = final_k
        return bm25
    if dense_retriever is None:
        raise ValueError(f"{mode} requires a dense_retriever")
    if mode in {"dense", "dense_rerank"}:
        base = dense_retriever
    else:
        base = HybridRetriever(dense_retriever, bm25, top_k=candidate_k,
                               dense_candidate_k=candidate_k,
                               bm25_candidate_k=candidate_k, rrf_k=rrf_k)
    if mode in {"dense", "hybrid"}:
        if mode == "dense":
            return _LimitRetriever(base, final_k)
        base.top_k = final_k
        return base
    return RerankingRetriever(base, reranker or LexicalOverlapReranker(),
                              candidate_k=candidate_k, final_k=final_k)


class _LimitRetriever:
    def __init__(self, retriever: Any, top_k: int) -> None:
        self.retriever, self.top_k = retriever, top_k

    def invoke(self, query: str, config: Any | None = None) -> list[Document]:
        del config
        return self.retriever.invoke(query)[: self.top_k]
