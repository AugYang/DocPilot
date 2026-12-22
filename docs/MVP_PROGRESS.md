# DocPilot MVP Progress

Last updated: 2026-11-17 (Australia/Sydney)

## Completed modules

- Phase 1–3 preserved; Enterprise V2 is not indexed automatically.
- Phase 4 local reranker and unified retrieval modes completed.
- Phase 5 FastAPI upload/list/delete/retrieve/chat/history API completed.
- Phase 6 SQLite metadata and recovery statuses completed.
- Phase 7 Docker/Compose, health check, environment template, and volume completed.
- Phase 8 Fake end-to-end pipeline and guarded real smoke entry completed.

## Modified files

- `pyproject.toml`, `uv.lock`: FastAPI, Uvicorn, multipart upload, PDF, HTTP client.
- Added `src/rag/api/`, `src/rag/storage/`, reranker/retrieval factory, API-backed
  Streamlit app, Docker files, MVP tests, architecture/demo docs, and real smoke tool.
- Updated configuration, README, environment template, dependencies, and lockfile.

## Tests run

- First MVP full suite: 52 passed, with one duplicate-route warning subsequently fixed.
- Final verification: 52 passed, 2 existing LangChain deprecation warnings.
- `git diff --check`, Python compileall, and `docker compose config -q` passed.

## Remaining tasks

1. With explicit approval, run real Enterprise indexing, dense/hybrid benchmark,
   and Qwen chat smoke test.

## Current blockers

- None. Real indexing/chat remains intentionally unexecuted pending user approval.

## Recovery commands

```bash
cd DocPilot
git status --short
uv run pytest -q
uv run python -m compileall -q src tools
docker compose config
```

## External API status

- No real Embedding, LLM, or reranker API has been called.
- No model has been downloaded.
