# End-to-End Demo

1. Copy `.env.example` to `.env`; supply a real key only for intentional live use.
2. Start `uv run uvicorn rag.api.main:app --reload`.
3. Start `uv run streamlit run src/rag/app_api.py`.
4. Check `/health` and browse `http://localhost:8000/docs`.
5. Upload TXT, Markdown, or a text-based PDF; inspect `GET /documents`.
6. Use `POST /retrieve` with `hybrid_rerank`.
7. Use `POST /chat`, inspect sources, then inspect session messages.
8. Run the Enterprise V2 evaluation commands from README.
9. Delete only the test document with `DELETE /documents/{document_id}`.

Offline automated demo:

```bash
uv run pytest tests/test_mvp_api.py -q
```

Explicitly guarded real-provider smoke entry:

```bash
uv run python tools/real_api_smoke.py path/to/test.txt \
  --question "这份文档的核心规则是什么？" --delete
```

It requires typing `REAL_API` and is never invoked by pytest.
