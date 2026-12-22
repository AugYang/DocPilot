"""Build a stable offline chunk snapshot from an evaluation corpus manifest."""

from __future__ import annotations

import hashlib
import json

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config_data import Settings, settings
from rag.evaluation.index_corpus import load_corpus_items
from rag.evaluation.runner import EvaluationDataset


def build_corpus_documents(
    dataset: EvaluationDataset,
    app_settings: Settings = settings,
) -> list[Document]:
    """Apply the production chunk strategy without embeddings or API calls."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=app_settings.chunk_size,
        chunk_overlap=app_settings.chunk_overlap,
        separators=list(app_settings.separators),
        length_function=len,
    )
    documents: list[Document] = []
    for item in load_corpus_items(dataset):
        chunks = [chunk for chunk in splitter.split_text(item.text) if chunk.strip()]
        for chunk_index, chunk in enumerate(chunks):
            chunk_id = f"{item.document_id}:{chunk_index}"
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "document_id": item.document_id,
                        "chunk_index": chunk_index,
                        "chunk_id": chunk_id,
                        "source": item.source,
                    },
                )
            )
    return documents


def corpus_fingerprint(documents: list[Document]) -> str:
    """Hash ordered chunk IDs and content for reproducible experiment records."""
    snapshot = [
        {"chunk_id": item.metadata["chunk_id"], "content": item.page_content}
        for item in sorted(documents, key=lambda value: str(value.metadata["chunk_id"]))
    ]
    payload = json.dumps(snapshot, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
