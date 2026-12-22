from pathlib import Path

import pytest

from rag.evaluation.index_corpus import load_corpus_items, print_plan
from rag.evaluation.runner import EvaluationDataset, EvaluationSample, load_dataset
from rag.config_data import PROJECT_ROOT


def test_repository_manifest_files_are_verified() -> None:
    dataset = load_dataset(PROJECT_ROOT / "evaluation/datasets/retrieval_eval.json")
    items = load_corpus_items(dataset)
    assert len(items) == 5
    assert {item.document_id for item in items} == {
        item["document_id"] for item in dataset.corpus
    }


def test_manifest_md5_mismatch_is_rejected(tmp_path: Path) -> None:
    corpus_file = tmp_path / "corpus.txt"
    corpus_file.write_text("actual", encoding="utf-8")
    dataset = EvaluationDataset(
        name="invalid",
        benchmark_type="synthetic",
        evaluation_level="document",
        samples=(EvaluationSample("q", ("wrong",)),),
        corpus=(
            {
                "source": "corpus.txt",
                "path": "corpus.txt",
                "document_id": "wrong",
            },
        ),
    )
    with pytest.raises(ValueError, match="MD5 mismatch"):
        load_corpus_items(dataset, project_root=tmp_path)


def test_plan_skips_existing_documents_without_indexing(tmp_path: Path) -> None:
    dataset = load_dataset(PROJECT_ROOT / "evaluation/datasets/retrieval_eval.json")
    items = load_corpus_items(dataset)
    output: list[str] = []
    pending = print_plan(
        items,
        "rag_benchmark",
        tmp_path / "md5.rag_benchmark.text",
        {items[0].document_id},
        printer=output.append,
    )
    assert len(pending) == 4
    assert any("SKIP (already indexed)" in line for line in output)
    assert any("up to 4 document embedding writes" in line for line in output)
