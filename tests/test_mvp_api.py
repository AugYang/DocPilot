import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from rag.api.document_service import DocumentService, parse_document
from rag.api.main import AppServices, create_app
from rag.config_data import Settings
from rag.knowledge_base import KnowledgeBaseService, get_string_md5
from rag.retrieval.reranker import LexicalOverlapReranker, RerankingRetriever
from rag.storage import Database


class FakeVectorStore:
    def __init__(self) -> None:
        self.items = []

    def add_texts(self, texts, metadatas, ids):
        self.items.extend(zip(ids, texts, metadatas))

    def delete(self, where):
        self.items = [item for item in self.items if item[2].get("document_id") != where["document_id"]]

    def get(self, include):
        return {"ids": [item[0] for item in self.items],
                "documents": [item[1] for item in self.items],
                "metadatas": [item[2] for item in self.items]}


class FakeDenseRetriever:
    def __init__(self, store, top_k): self.store, self.top_k = store, top_k
    def invoke(self, query):
        values = [Document(page_content=text, metadata=metadata) for _, text, metadata in self.store.items]
        return sorted(values, key=lambda item: (query not in item.page_content,
                                                item.metadata["chunk_id"]))[:self.top_k]


class FakeVectorService:
    def __init__(self, store): self.vector_store = store
    def get_retriever(self, top_k): return FakeDenseRetriever(self.vector_store, top_k)


class FakeChain:
    def invoke(self, payload, config):
        return f"离线回答：{payload['input']} ({config['configurable']['session_id']})"


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings(persist_directory=tmp_path / "chroma", md5_path=tmp_path / "md5.text",
                        sqlite_path=tmp_path / "docpilot.db", chat_history_directory=tmp_path / "history",
                        chunk_size=40, chunk_overlap=5)
    store = FakeVectorStore()
    database = Database(settings.sqlite_path)
    knowledge = KnowledgeBaseService(settings, vector_store=store)
    documents = DocumentService(database, knowledge, store)
    services = AppServices(database, documents, FakeVectorService(store),
                           chat_factory=lambda: SimpleNamespace(chain=FakeChain()))
    return TestClient(create_app(services)), store, database


def test_health_and_openapi(client):
    api, _, _ = client
    assert api.get("/health").json()["status"] == "ok"
    assert "/documents/upload" in api.get("/openapi.json").json()["paths"]


def test_upload_list_retrieve_chat_history_delete_e2e(client):
    api, store, database = client
    text = "Aurora X1 支持 45W 有线快充。"
    response = api.post("/documents/upload", files={"file": ("guide.md", text.encode(), "text/markdown")})
    assert response.status_code == 201
    document_id = response.json()["id"]
    assert document_id == get_string_md5(text)
    assert response.json()["status"] == "active"
    assert api.get("/documents").json()["count"] == 1
    assert store.items

    retrieved = api.post("/retrieve", json={"query": "45W 快充", "mode": "hybrid_rerank",
                                              "candidate_k": 5, "top_k": 1})
    assert retrieved.status_code == 200
    assert retrieved.json()["items"][0]["source"] == "guide.md"
    assert retrieved.json()["items"][0]["metadata"]["document_id"] == document_id

    chat = api.post("/chat", json={"query": "45W 快充", "session_id": "session-1",
                                    "mode": "dense_rerank", "candidate_k": 5, "top_k": 1})
    assert chat.status_code == 200
    assert chat.json()["sources"][0]["source"] == "guide.md"
    messages = api.get("/sessions/session-1/messages").json()["items"]
    assert [message["role"] for message in messages] == ["human", "ai"]
    assert json.loads(messages[1]["sources_json"])[0]["source"] == "guide.md"

    assert api.delete(f"/documents/{document_id}").status_code == 200
    assert database.get_document(document_id)["status"] == "deleted"
    assert store.items == []
    assert api.get("/documents").json() == {"items": [], "count": 0}
    restored = api.post("/documents/upload", files={"file": ("renamed.md", text.encode(), "text/markdown")})
    assert restored.json()["filename"] == "renamed.md"
    assert restored.json()["status"] == "active"
    assert store.items


def test_new_session_before_first_message(client):
    api, _, database = client
    first, second = [api.post("/sessions").json()["id"] for _ in range(2)]
    assert first != second
    sessions = api.get("/sessions").json()["items"]
    assert [s["id"] for s in sessions] == [second, first]
    assert all(s["title"] is None for s in sessions)
    database.add_message(first, "human", "第一条提问")
    database.add_message(first, "ai", "回答")
    assert api.get(f"/sessions/{second}/messages").json()["items"] == []
    titles = {s["id"]: s["title"] for s in api.get("/sessions").json()["items"]}
    assert titles == {first: "第一条提问", second: None}


def test_ui_sessions_and_delete_confirmation(client, monkeypatch):
    import httpx
    from streamlit.testing.v1 import AppTest

    api, store, database = client
    api.post("/documents/upload", files={"file": ("example.md", b"demo", "text/markdown")})
    for method in ("get", "post", "delete"):
        monkeypatch.setattr(httpx, method, getattr(api, method))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "src/rag/app_api.py")).run()
    assert not database.list_sessions()
    app.button(key="new").click().run()
    first = app.session_state["session_id"]
    assert database.list_sessions()[0]["id"] == first
    app.chat_input[0].set_value("demo").run()
    app.button(key="new").click().run()
    assert len(database.list_sessions()) == 2
    assert not app.chat_message
    app.selectbox(key="history").select(first).run()
    assert len(app.chat_message) == 2
    assert app.session_state["session_id"] == first
    app.segmented_control[0].set_value("文档管理").run()
    delete_key = "delete_" + database.list_documents()[0]["id"]
    app.button(key=delete_key).click().run()
    next(b for b in app.button if b.label == "取消").click().run()
    assert store.items
    app.button(key=delete_key).click().run()
    app.button(key="confirm_delete").click().run()
    assert not app.exception and not store.items and not database.list_documents()


def test_invalid_upload_and_request_validation(client):
    api, _, _ = client
    assert api.post("/documents/upload", files={"file": ("bad.exe", b"x", "application/octet-stream")}).status_code == 415
    assert api.post("/retrieve", json={"query": "q", "mode": "dense", "candidate_k": 1,
                                        "top_k": 2}).status_code == 400
    assert api.delete("/documents/missing").status_code == 404


def test_text_parser_and_scanned_pdf_error():
    assert parse_document("note.txt", "你好".encode()) == "你好"
    with pytest.raises(ValueError, match="Only TXT"):
        parse_document("x.docx", b"x")
    with pytest.raises(ValueError, match="Unable to parse PDF"):
        parse_document("x.pdf", b"not-pdf")


def test_database_document_and_session_operations(tmp_path: Path):
    database = Database(tmp_path / "db.sqlite")
    database.ensure_knowledge_base()
    database.upsert_document("doc", "a.txt", "text/plain", "active", chunk_count=2)
    assert database.get_document("doc")["chunk_count"] == 2
    database.add_message("s1", "human", "hello")
    assert database.list_messages("s1")[0]["content"] == "hello"


def test_reranker_preserves_metadata_and_fake_injection():
    documents = [Document(page_content="普通内容", metadata={"chunk_id": "a:0", "source": "a"}),
                 Document(page_content="AX1 45W 快充", metadata={"chunk_id": "b:0", "source": "b"})]
    reranked = LexicalOverlapReranker().rerank("45W 快充", documents, 1)
    assert reranked[0].metadata["source"] == "b"
    assert reranked[0].metadata["pre_rerank_rank"] == 2

    fake = Mock()
    fake.rerank.return_value = [documents[0]]
    base = SimpleNamespace(invoke=lambda query: documents)
    assert RerankingRetriever(base, fake, candidate_k=2, final_k=1).invoke("q") == [documents[0]]
    fake.rerank.assert_called_once()
