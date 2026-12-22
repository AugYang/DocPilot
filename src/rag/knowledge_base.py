"""Knowledge-base ingestion, chunking, metadata, and content deduplication."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config_data import Settings, settings
from .embeddings import create_embeddings

logger = logging.getLogger(__name__)


def collection_md5_path(
    collection_name: str,
    app_settings: Settings = settings,
) -> Path:
    """Return a collection-scoped success ledger without changing the default."""
    if collection_name == app_settings.collection_name:
        return app_settings.md5_path
    safe_name = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in collection_name
    )
    if not safe_name:
        raise ValueError("collection_name must contain at least one safe character")
    return app_settings.md5_path.with_name(f"md5.{safe_name}.text")


def get_string_md5(input_str: str, encoding: str = "utf-8") -> str:
    """Return a stable MD5 digest for text content."""
    return hashlib.md5(input_str.encode(encoding=encoding)).hexdigest()


def check_md5(md5_str: str, record_path: Path | str | None = None) -> bool:
    """Check whether a digest exists without changing the record file."""
    path = Path(record_path or settings.md5_path)
    if not path.exists():
        return False
    with path.open("r", encoding="utf-8") as file:
        return md5_str in {line.strip() for line in file if line.strip()}


def save_md5(md5_str: str, record_path: Path | str | None = None) -> None:
    """Append a successfully indexed content digest to the record file."""
    path = Path(record_path or settings.md5_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(f"{md5_str}\n")


def remove_md5(md5_str: str, record_path: Path | str | None = None) -> None:
    """Remove one digest after its vector chunks were successfully deleted."""
    path = Path(record_path or settings.md5_path)
    if not path.exists():
        return
    remaining = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip() and line.strip() != md5_str]
    path.write_text("".join(f"{item}\n" for item in remaining), encoding="utf-8")


class KnowledgeBaseService:
    """Split and index text in Chroma after content-level deduplication."""

    def __init__(
        self,
        app_settings: Settings = settings,
        vector_store: Any | None = None,
        embedding: Any | None = None,
        collection_name: str | None = None,
        md5_path: Path | str | None = None,
    ) -> None:
        self.settings = app_settings
        self.collection_name = collection_name or self.settings.collection_name
        self.md5_path = (
            Path(md5_path)
            if md5_path is not None
            else collection_md5_path(self.collection_name, self.settings)
        )
        if (
            self.collection_name != self.settings.collection_name
            and self.md5_path.resolve() == self.settings.md5_path.resolve()
        ):
            raise ValueError("A non-default collection must use an independent md5_path")
        self.settings.persist_directory.mkdir(parents=True, exist_ok=True)
        if vector_store is None:
            embedding = embedding or create_embeddings(self.settings)
            vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=embedding,
                persist_directory=str(self.settings.persist_directory),
            )
        self.chroma = vector_store
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=list(self.settings.separators),
            length_function=len,
        )
        self.spliter = self.splitter  # Backward-compatible typo.

    def split_text(self, data: str) -> list[str]:
        """Split non-empty text and discard whitespace-only chunks."""
        if not data or not data.strip():
            return []
        return [chunk for chunk in self.splitter.split_text(data) if chunk.strip()]

    def upload_by_str(self, data: str, filename: str) -> str:
        """Index text and record its digest only after Chroma succeeds."""
        chunks = self.split_text(data)
        if not chunks:
            return "[失败]文件内容为空，未写入知识库"

        content_md5 = get_string_md5(data)
        if check_md5(content_md5, self.md5_path):
            logger.info("Skipping duplicate content: %s", filename)
            return "[跳过]内容已经存在于知识库中"

        document_id = content_md5
        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        metadatas = [
            {
                "source": filename,
                "create_time": created_at,
                "chunk_index": index,
                "document_id": document_id,
                "chunk_id": f"{document_id}:{index}",
            }
            for index, _ in enumerate(chunks)
        ]
        chunk_ids = [f"{document_id}:{index}" for index in range(len(chunks))]

        try:
            self.chroma.add_texts(texts=chunks, metadatas=metadatas, ids=chunk_ids)
        except Exception:
            logger.exception("Failed to index document %s", filename)
            raise

        save_md5(content_md5, self.md5_path)
        logger.info("Indexed %s with %d chunks", filename, len(chunks))
        return "[成功]内容已经成功载入向量库"


# Preserve the original misspelled public name for current callers.
KnowleageBaseService = KnowledgeBaseService
