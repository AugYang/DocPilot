"""Chroma vector-store and retriever construction."""

from __future__ import annotations

from typing import Any

from langchain_chroma import Chroma

from .config_data import Settings, settings
from .embeddings import create_embeddings


class VectorStoreService:
    """Own the persistent Chroma instance used by retrieval."""

    def __init__(
        self,
        embedding: Any | None = None,
        app_settings: Settings = settings,
        vector_store: Any | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.settings = app_settings
        self.collection_name = collection_name or self.settings.collection_name
        self.embedding = embedding or create_embeddings(self.settings)
        self.settings.persist_directory.mkdir(parents=True, exist_ok=True)
        self.vector_store = vector_store or Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding,
            persist_directory=str(self.settings.persist_directory),
        )

    def get_retriever(self, top_k: int | None = None) -> Any:
        """Return a similarity retriever with an optional per-run top-k override."""
        retrieval_k = top_k if top_k is not None else self.settings.retrieval_top_k
        if retrieval_k <= 0:
            raise ValueError("top_k must be greater than zero")
        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": retrieval_k},
        )
