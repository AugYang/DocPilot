# Phase 3 Progress

Last updated: 2026-11-17 (Australia/Sydney)

## Current status

- Baseline inspected at commit 49ba899.
- Phase 3A–3D implementation is complete pending user review and optional real indexing.
- No real Embedding or LLM API call has been made during Phase 3.
- User-owned changes in md5.text and untracked config_data.py.orig/.rej are preserved.

## Completed stages

1. Inspected the baseline and preserved user-owned files.
2. Added Enterprise Benchmark V2: 30 documents, 35 chunks, 60 questions.
3. Added an offline validator; referential integrity and duplicate checks pass.
4. Added mixed Chinese/SKU BM25, Hybrid retrieval, and deterministic RRF.
5. Unified dense/BM25/hybrid runner metadata and comparison output.
6. Ran the full offline test suite and an offline BM25 baseline.

## Files added or modified

- See Git status for the complete Phase 3 change set. No commit has been created.

## Tests

- `uv run pytest -q`: 46 passed, 2 dependency deprecation warnings.
- Dataset validator: valid; 30 documents, 35 chunks, 60 questions, 8 multi-document questions.
- BM25 offline baseline report: `evaluation/reports/20261117T021740+1100_ab5f7016`.

## Remaining work

1. User reviews the implementation and synthetic labels.
2. With explicit approval, index `rag_enterprise_benchmark` using `--execute`.
3. After indexing, run paid dense and hybrid experiments.

## Blockers

- None currently.
- Dense/hybrid real experiments require explicit user approval because they use
  DashScope query embeddings.

## Safe recovery

1. Read this file.
2. Run git status --short and inspect actual diffs.
3. Run uv run pytest -q before continuing if implementation has progressed.
4. Continue from the first incomplete stage; do not recreate completed artifacts.
5. Never run index_corpus.py with --execute or a dense/hybrid benchmark without
   explicit user approval.

## Planned commands

~~~bash
uv run pytest -q
uv run python -m rag.evaluation.dataset_validator \
  --dataset evaluation/datasets/enterprise_v2.json
uv run python -m rag.evaluation.index_corpus \
  --dataset evaluation/datasets/enterprise_v2.json \
  --collection-name rag_enterprise_benchmark
~~~

The index command above is a dry run unless --execute is explicitly added.
