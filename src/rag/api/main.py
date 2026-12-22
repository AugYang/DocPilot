"""DocPilot FastAPI application and dependency-injectable MVP services."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag.config_data import settings
from rag.knowledge_base import KnowledgeBaseService
from rag.rag_service import RagService
from rag.retrieval import build_retriever
from rag.storage import Database
from rag.vector_store import VectorStoreService

from .document_service import DocumentService


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    mode: str = "hybrid"
    candidate_k: int = Field(default=20, ge=1, le=100)
    top_k: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=0)


class ChatRequest(RetrieveRequest):
    session_id: str = Field(default="default", min_length=1, max_length=128)


@dataclass
class AppServices:
    database: Database
    documents: DocumentService
    vector_service: Any
    chat_factory: Callable[[], Any]

    def corpus_documents(self) -> list[Any]:
        from langchain_core.documents import Document
        payload = self.vector_service.vector_store.get(include=["documents", "metadatas"])
        return [Document(page_content=text, metadata=metadata or {}) for text, metadata in
                zip(payload.get("documents", []), payload.get("metadatas", []))]

    def retrieve(self, request: RetrieveRequest) -> list[Any]:
        if request.top_k > request.candidate_k:
            raise ValueError("top_k cannot exceed candidate_k")
        dense = None
        if request.mode != "bm25":
            dense = self.vector_service.get_retriever(request.candidate_k)
        retriever = build_retriever(request.mode, dense_retriever=dense,
                                    corpus_documents=self.corpus_documents(),
                                    candidate_k=request.candidate_k, final_k=request.top_k,
                                    rrf_k=request.rrf_k)
        return retriever.invoke(request.query)


def default_services() -> AppServices:
    database = Database(settings.sqlite_path)
    vector_service = VectorStoreService(app_settings=settings)
    knowledge_base = KnowledgeBaseService(app_settings=settings,
                                          vector_store=vector_service.vector_store)
    documents = DocumentService(database, knowledge_base, vector_service.vector_store)
    return AppServices(database, documents, vector_service,
                       chat_factory=lambda: RagService(app_settings=settings,
                                                       vector_service=vector_service))


def serialize_document(document: Any) -> dict[str, Any]:
    return {"content": document.page_content, "metadata": document.metadata,
            "source": document.metadata.get("source", "unknown")}


def create_app(services: AppServices | None = None) -> FastAPI:
    app = FastAPI(title="DocPilot API", version="0.1.0",
                  description="Retrieval-augmented knowledge base MVP")
    app.state.services = services

    def get_services() -> AppServices:
        if app.state.services is None:
            app.state.services = default_services()
        return app.state.services

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "docpilot-api"}

    @app.post("/documents/upload", status_code=201)
    async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
        try:
            return get_services().documents.upload(file.filename or "unnamed",
                                                   file.content_type or "application/octet-stream",
                                                   await file.read())
        except ValueError as exc:
            raise HTTPException(415, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, "Document indexing failed") from exc

    @app.get("/documents")
    def list_documents() -> dict[str, Any]:
        documents = get_services().database.list_documents()
        return {"items": documents, "count": len(documents)}

    @app.delete("/documents/{document_id}")
    def delete_document(document_id: str) -> dict[str, str]:
        try:
            get_services().documents.delete(document_id)
        except KeyError as exc:
            raise HTTPException(404, "Document not found") from exc
        except Exception as exc:
            raise HTTPException(500, "Document deletion failed; status marked for recovery") from exc
        return {"document_id": document_id, "status": "deleted"}

    @app.post("/retrieve")
    def retrieve(request: RetrieveRequest) -> dict[str, Any]:
        try:
            documents = get_services().retrieve(request)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"mode": request.mode, "items": [serialize_document(item) for item in documents]}

    @app.post("/chat")
    def chat(request: ChatRequest) -> dict[str, Any]:
        services = get_services()
        try:
            sources = services.retrieve(request)
            services.database.add_message(request.session_id, "human", request.query)
            answer = services.chat_factory().chain.invoke(
                {"input": request.query}, {"configurable": {"session_id": request.session_id}}
            )
            serialized_sources = [serialize_document(item) for item in sources]
            services.database.add_message(request.session_id, "ai", str(answer),
                                          json.dumps(serialized_sources, ensure_ascii=False))
            return {"answer": str(answer), "session_id": request.session_id,
                    "sources": serialized_sources, "streaming_supported": False,
                    "streaming_extension": "POST /chat/stream (future SSE endpoint)"}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(503, "Chat provider unavailable") from exc

    @app.post("/sessions", status_code=201)
    def create_session() -> dict[str, str]:
        session_id = uuid.uuid4().hex
        get_services().database.ensure_session(session_id)
        return {"id": session_id}

    @app.get("/sessions")
    def list_sessions() -> dict[str, Any]:
        return {"items": get_services().database.list_sessions()}

    @app.get("/sessions/{session_id}/messages")
    def messages(session_id: str) -> dict[str, Any]:
        return {"items": get_services().database.list_messages(session_id)}

    return app


app = create_app()
