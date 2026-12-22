"""Dense + BM25 retrieval fused with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document


def _chunk_id(document: Document) -> str:
    chunk_id = document.metadata.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    document_id = document.metadata.get("document_id")
    chunk_index = document.metadata.get("chunk_index")
    if document_id is None or chunk_index is None:
        raise ValueError("Hybrid retrieval requires chunk_id or document_id + chunk_index")
    return f"{document_id}:{chunk_index}"


def reciprocal_rank_fusion(
    rankings: Sequence[tuple[str, Sequence[Document]]],
    *,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[Document]:
    """Fuse rankings by stable chunk ID without comparing raw score scales."""
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    fused: dict[str, dict[str, Any]] = {}
    for source, documents in rankings:
        seen_in_source: set[str] = set()
        for rank, document in enumerate(documents, start=1):
            chunk_id = _chunk_id(document)
            if chunk_id in seen_in_source:
                continue
            seen_in_source.add(chunk_id)
            entry = fused.setdefault(
                chunk_id,
                {
                    "document": document,
                    "score": 0.0,
                    "best_rank": rank,
                    "sources": [],
                    "ranks": {},
                },
            )
            entry["score"] += 1.0 / (rrf_k + rank)
            entry["best_rank"] = min(entry["best_rank"], rank)
            entry["sources"].append(source)
            entry["ranks"][source] = rank

    ordered = sorted(
        fused.items(),
        key=lambda item: (-item[1]["score"], item[1]["best_rank"], item[0]),
    )[:top_k]
    results: list[Document] = []
    for chunk_id, entry in ordered:
        document = entry["document"]
        metadata = dict(document.metadata)
        metadata.update(
            {
                "chunk_id": chunk_id,
                "retrieval_method": "hybrid_rrf",
                "retrieval_sources": sorted(entry["sources"]),
                "rrf_score": entry["score"],
                "source_ranks": dict(sorted(entry["ranks"].items())),
            }
        )
        results.append(Document(page_content=document.page_content, metadata=metadata))
    return results


class HybridRetriever:
    """Retrieve independent dense/BM25 candidates and fuse them with RRF."""

    retrieval_method = "hybrid"

    def __init__(
        self,
        dense_retriever: Any,
        bm25_retriever: Any,
        *,
        top_k: int = 5,
        dense_candidate_k: int = 20,
        bm25_candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        if min(top_k, dense_candidate_k, bm25_candidate_k) <= 0:
            raise ValueError("top_k and candidate K values must be greater than zero")
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.top_k = top_k
        self.dense_candidate_k = dense_candidate_k
        self.bm25_candidate_k = bm25_candidate_k
        self.rrf_k = rrf_k

    def invoke(self, query: str, config: Any | None = None) -> list[Document]:
        del config
        dense = self.dense_retriever.invoke(query)[: self.dense_candidate_k]
        bm25 = self.bm25_retriever.invoke(query)[: self.bm25_candidate_k]
        return reciprocal_rank_fusion(
            [("dense", dense), ("bm25", bm25)],
            rrf_k=self.rrf_k,
            top_k=self.top_k,
        )
