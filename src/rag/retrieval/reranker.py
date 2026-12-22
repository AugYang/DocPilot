"""Optional, dependency-light reranking for the DocPilot MVP."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from langchain_core.documents import Document

from .bm25_retriever import ChineseMixedTokenizer


class Reranker(Protocol):
    def rerank(self, query: str, documents: Sequence[Document], top_k: int) -> list[Document]: ...


class LexicalOverlapReranker:
    """Local deterministic baseline; no model download or external request."""

    name = "lexical_overlap_v1"

    def __init__(self, tokenizer: ChineseMixedTokenizer | None = None) -> None:
        self.tokenizer = tokenizer or ChineseMixedTokenizer()

    def rerank(self, query: str, documents: Sequence[Document], top_k: int) -> list[Document]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        query_tokens = set(self.tokenizer(query))
        scored = []
        for original_rank, document in enumerate(documents, start=1):
            document_tokens = set(self.tokenizer(document.page_content))
            score = len(query_tokens & document_tokens) / max(len(query_tokens), 1)
            scored.append((score, original_rank, document))
        ranked = sorted(scored, key=lambda item: (-item[0], item[1]))[:top_k]
        results = []
        for score, original_rank, document in ranked:
            metadata = dict(document.metadata)
            metadata.update({"reranker": self.name, "rerank_score": score,
                             "pre_rerank_rank": original_rank})
            results.append(Document(page_content=document.page_content, metadata=metadata))
        return results


class RerankingRetriever:
    """LangChain-compatible wrapper that reranks a candidate retriever."""

    def __init__(self, retriever: Any, reranker: Reranker, *, candidate_k: int, final_k: int) -> None:
        if min(candidate_k, final_k) <= 0 or final_k > candidate_k:
            raise ValueError("Require 0 < final_k <= candidate_k")
        self.retriever, self.reranker = retriever, reranker
        self.candidate_k, self.final_k = candidate_k, final_k

    def invoke(self, query: str, config: Any | None = None) -> list[Document]:
        del config
        candidates = self.retriever.invoke(query)[: self.candidate_k]
        return self.reranker.rerank(query, candidates, self.final_k)
