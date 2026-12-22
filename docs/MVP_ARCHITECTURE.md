# DocPilot MVP Architecture

```text
Streamlit -> FastAPI -> DocumentService -> parser -> KnowledgeBaseService -> ChromaDB
                    -> RetrievalFactory -> dense / BM25 / RRF hybrid -> reranker
                    -> RagService -> Qwen-compatible API
                    -> SQLite -> documents / knowledge bases / sessions / messages
```

SQLite has four tables: `knowledge_bases`, `documents`, `chat_sessions`, and
`chat_messages`. Chroma remains the source of vector chunks. Upload moves through
`processing -> active/failed`; deletion moves through
`deleting -> deleted/delete_failed`. Successful deletion removes matching Chroma
chunks and the collection MD5 ledger entry. Historical Chroma records without
`document_id` cannot be safely managed through the API and remain untouched.

`LexicalOverlapReranker` is a deterministic, zero-download baseline. It preserves
metadata and adds `rerank_score` and `pre_rerank_rank`. A future cross-encoder can
implement the same `rerank(query, documents, top_k)` protocol.

Chat is currently non-streaming; the response declares a future SSE extension.
OpenAPI is available at `/docs` and `/openapi.json`.
