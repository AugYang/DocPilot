import csv
import hashlib
import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from rag.config_data import PROJECT_ROOT
from rag.evaluation.runner import (
    EvaluationDataset,
    EvaluationSample,
    evaluate_dataset,
    extract_ranked_ids,
    load_dataset,
    validate_indexed_corpus,
    write_reports,
)


class FakeRetriever:
    invoke_count = 0

    def __init__(self, top_k: int) -> None:
        self.top_k = top_k

    def invoke(self, question: str) -> list[Document]:
        type(self).invoke_count += 1
        rankings = {
            "shipping": ["noise", "shipping"],
            "returns": ["returns", "noise"],
        }
        return [
            Document(
                page_content=document_id,
                metadata={"document_id": document_id, "chunk_index": 0, "source": "fake"},
            )
            for document_id in rankings[question][: self.top_k]
        ]


def make_dataset() -> EvaluationDataset:
    return EvaluationDataset(
        name="offline-test",
        benchmark_type="synthetic",
        evaluation_level="document",
        samples=(
            EvaluationSample("shipping", ("shipping",)),
            EvaluationSample("returns", ("returns",)),
        ),
    )


def test_repository_dataset_loads_and_manifest_hashes_match() -> None:
    path = PROJECT_ROOT / "evaluation/datasets/retrieval_eval.json"
    dataset = load_dataset(path)
    assert dataset.benchmark_type == "synthetic"
    assert len(dataset.samples) == 13

    for corpus_item in dataset.corpus:
        corpus_path = PROJECT_ROOT / corpus_item["path"]
        digest = hashlib.md5(corpus_path.read_bytes()).hexdigest()
        assert digest == corpus_item["document_id"]


def test_dataset_loader_rejects_empty_ground_truth(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(
        json.dumps(
            {
                "name": "invalid",
                "benchmark_type": "synthetic",
                "samples": [{"question": "q", "relevant_document_ids": []}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty Ground Truth"):
        load_dataset(path)


def test_missing_benchmark_corpus_is_rejected_before_evaluation() -> None:
    dataset = load_dataset(PROJECT_ROOT / "evaluation/datasets/retrieval_eval.json")

    class EmptyVectorStore:
        def get(self, **kwargs):
            return {"metadatas": [None, {"source": "legacy.txt"}]}

    with pytest.raises(ValueError, match="Benchmark Collection preflight"):
        validate_indexed_corpus(dataset, EmptyVectorStore())


def test_strict_preflight_rejects_manifest_external_documents() -> None:
    dataset = EvaluationDataset(
        name="strict",
        benchmark_type="synthetic",
        evaluation_level="document",
        samples=(EvaluationSample("q", ("expected",)),),
        corpus=({"document_id": "expected"},),
    )

    class MixedVectorStore:
        def get(self, **kwargs):
            return {
                "ids": ["expected:0", "extra:0"],
                "documents": ["expected", "extra"],
                "metadatas": [
                    {"document_id": "expected", "chunk_index": 0, "source": "a.txt"},
                    {"document_id": "extra", "chunk_index": 0, "source": "b.txt"},
                ],
            }

    with pytest.raises(ValueError, match="manifest-external"):
        validate_indexed_corpus(dataset, MixedVectorStore(), strict=True)


def test_fake_retriever_full_evaluation_flow() -> None:
    FakeRetriever.invoke_count = 0
    timestamps = iter([0.00, 0.01, 0.01, 0.03])
    summary, rows = evaluate_dataset(
        make_dataset(),
        FakeRetriever,
        [1, 3],
        embedding_model="fake-embedding",
        collection_name="fake-collection",
        clock=lambda: next(timestamps),
    )

    assert len(rows) == 4
    assert summary["synthetic_benchmark"] is True
    assert summary["top_k"] == [1, 3]
    assert summary["experiments"][0]["recall_at_k"] == 0.5
    assert summary["experiments"][1]["recall_at_k"] == 1.0
    assert summary["experiments"][1]["mrr"] == pytest.approx(0.75)
    assert summary["experiments"][0]["average_latency_ms"] is None
    assert summary["retrieval_latency_benchmark"]["status"] == "not_run"
    assert summary["retrieval_quality_evaluation"][
        "average_max_k_query_latency_ms"
    ] == pytest.approx(15.0)
    assert FakeRetriever.invoke_count == len(make_dataset().samples)


def test_legacy_metadata_is_reported_without_changing_rank() -> None:
    documents = [
        Document(page_content="legacy", metadata={}),
        Document(
            page_content="new",
            metadata={"document_id": "doc", "source": "new.txt"},
        ),
    ]
    document_ids, chunk_ids, chroma_ids, fingerprints, warnings = extract_ranked_ids(
        documents
    )
    assert document_ids == ["__missing_document_id_at_rank_1__", "doc"]
    assert chunk_ids == [
        "__missing_chunk_id_at_rank_1__",
        "__missing_chunk_id_at_rank_2__",
    ]
    assert chroma_ids == [
        "__unknown_chroma_id_at_rank_1__",
        "__unknown_chroma_id_at_rank_2__",
    ]
    assert len(fingerprints) == 2
    assert len([warning for warning in warnings if warning]) == 2


def test_report_output_format(tmp_path: Path) -> None:
    summary, rows = evaluate_dataset(
        make_dataset(),
        FakeRetriever,
        [1],
        embedding_model="fake",
        collection_name="fake",
    )
    report_dir = write_reports(summary, rows, tmp_path, run_id="fixed-run")

    saved_summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    with (report_dir / "results.csv").open(encoding="utf-8", newline="") as file:
        saved_rows = list(csv.DictReader(file))
    assert saved_summary["dataset_name"] == "offline-test"
    assert saved_summary["experiments"][0]["top_k"] == 1
    assert len(saved_rows) == 2
    assert {
        "question",
        "top_k",
        "retrieved_document_ids",
        "retrieved_chroma_ids",
        "retrieved_content_fingerprints",
        "relevant_document_ids",
        "recall",
        "hit",
        "reciprocal_rank",
        "latency_ms",
        "max_k_query_latency_ms",
    }.issubset(saved_rows[0])
    with pytest.raises(FileExistsError):
        write_reports(summary, rows, tmp_path, run_id="fixed-run")
