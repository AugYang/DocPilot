"""Document parsing and coordinated SQLite/Chroma lifecycle operations."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from rag.knowledge_base import KnowledgeBaseService, get_string_md5, remove_md5
from rag.storage import Database

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".pdf"}


def parse_document(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("Only TXT, Markdown, and text-based PDF files are supported")
    if suffix == ".pdf":
        try:
            text = "\n\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(content)).pages)
        except Exception as exc:
            raise ValueError("Unable to parse PDF") from exc
        if not text.strip():
            raise ValueError("PDF contains no extractable text; OCR is not supported")
        return text
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Text files must use UTF-8 encoding") from exc
    if not text.strip():
        raise ValueError("Document is empty")
    return text


class DocumentService:
    def __init__(self, database: Database, knowledge_base: KnowledgeBaseService,
                 vector_store: Any) -> None:
        self.database, self.knowledge_base, self.vector_store = database, knowledge_base, vector_store
        self.database.ensure_knowledge_base(collection_name=knowledge_base.collection_name)

    def upload(self, filename: str, content_type: str, content: bytes) -> dict[str, Any]:
        text = parse_document(filename, content)
        document_id = get_string_md5(text)
        chunks = self.knowledge_base.split_text(text)
        self.database.upsert_document(document_id, filename, content_type, "processing",
                                      chunk_count=len(chunks))
        try:
            result = self.knowledge_base.upload_by_str(text, filename)
            status = "active" if "成功" in result or "跳过" in result else "failed"
            return self.database.upsert_document(document_id, filename, content_type, status,
                                                 chunk_count=len(chunks),
                                                 error=None if status == "active" else result)
        except Exception as exc:
            self.database.set_document_status(document_id, "failed", str(exc))
            raise

    def delete(self, document_id: str) -> None:
        record = self.database.get_document(document_id)
        if record is None or record["status"] == "deleted":
            raise KeyError(document_id)
        self.database.set_document_status(document_id, "deleting")
        try:
            self.vector_store.delete(where={"document_id": document_id})
            remove_md5(document_id, self.knowledge_base.md5_path)
            self.database.set_document_status(document_id, "deleted")
        except Exception as exc:
            self.database.set_document_status(document_id, "delete_failed", str(exc))
            raise
