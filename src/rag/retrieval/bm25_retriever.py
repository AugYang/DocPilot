"""Offline BM25 retrieval with Chinese and exact-identifier tokenization."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import jieba
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

IDENTIFIER_PATTERN = re.compile(
    r"[A-Za-z]+(?:[-_/][A-Za-z0-9]+)+|"
    r"[A-Za-z]+\d+[A-Za-z0-9-]*|"
    r"\d+(?:\.\d+)?(?:m³/h|GB|TB|W|%|元|天|小时|分钟|个|件|台)?|"
    r"[\u4e00-\u9fff]+",
    re.IGNORECASE,
)


class ChineseMixedTokenizer:
    """Tokenize Chinese while preserving SKU, model, number, and unit tokens."""

    name = "jieba_exact_identifier_v1"

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for match in IDENTIFIER_PATTERN.finditer(text):
            segment = match.group(0)
            if re.fullmatch(r"[\u4e00-\u9fff]+", segment):
                tokens.extend(
                    token.strip().lower()
                    for token in jieba.cut(segment, cut_all=False)
                    if token.strip()
                )
            else:
                tokens.append(segment.lower())
        return tokens

    def __call__(self, text: str) -> list[str]:
        return self.tokenize(text)


class BM25Retriever:
    """Rank a fixed LangChain Document snapshot with BM25Okapi."""

    retrieval_method = "bm25"

    def __init__(
        self,
        documents: Sequence[Document],
        *,
        top_k: int = 5,
        tokenizer: ChineseMixedTokenizer | None = None,
        bm25_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        self.documents = list(documents)
        self.top_k = top_k
        self.tokenizer = tokenizer or ChineseMixedTokenizer()
        self.bm25_kwargs = bm25_kwargs or {}
        self._tokenized = [self.tokenizer(document.page_content) for document in self.documents]
        self._index = BM25Okapi(self._tokenized, **self.bm25_kwargs) if any(self._tokenized) else None

    def invoke(self, query: str, config: Any | None = None) -> list[Document]:
        """Return top-k Documents with traceable BM25 scores."""
        del config
        if self._index is None or not query.strip():
            return []
        query_tokens = self.tokenizer(query)
        scores = self._index.get_scores(query_tokens)
        query_token_set = set(query_tokens)
        ranked = sorted(
            enumerate(scores),
            key=lambda pair: (
                -float(pair[1]),
                -len(query_token_set.intersection(self._tokenized[pair[0]])),
                str(self.documents[pair[0]].metadata.get("chunk_id", pair[0])),
            ),
        )[: self.top_k]
        results: list[Document] = []
        for index, score in ranked:
            document = self.documents[index]
            metadata = dict(document.metadata)
            metadata.update(
                {
                    "retrieval_method": self.retrieval_method,
                    "bm25_score": float(score),
                    "retrieval_sources": ["bm25"],
                }
            )
            results.append(Document(page_content=document.page_content, metadata=metadata))
        return results
