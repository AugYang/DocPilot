"""Offline structural and Ground Truth validation for retrieval datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from rag.config_data import settings
from rag.evaluation.runner import load_dataset
from rag.retrieval.corpus import build_corpus_documents, corpus_fingerprint


def validate_dataset(path: Path | str) -> dict[str, Any]:
    dataset = load_dataset(path)
    documents = build_corpus_documents(dataset)
    manifest_ids = [str(item.get("document_id", "")) for item in dataset.corpus]
    chunk_ids = [str(document.metadata["chunk_id"]) for document in documents]
    content_hashes = [hashlib.sha256(document.page_content.encode()).hexdigest() for document in documents]
    question_ids = [sample.question_id for sample in dataset.samples]
    questions = [sample.question.strip() for sample in dataset.samples]
    errors: list[str] = []

    def duplicates(values: list[Any]) -> list[Any]:
        counts = Counter(values)
        return sorted(value for value, count in counts.items() if value and count > 1)

    duplicate_document_ids = duplicates(manifest_ids)
    duplicate_chunk_ids = duplicates(chunk_ids)
    duplicate_content_hashes = duplicates(content_hashes)
    duplicate_question_ids = duplicates(question_ids)
    duplicate_questions = duplicates(questions)
    for label, values in (
        ("document IDs", duplicate_document_ids), ("chunk IDs", duplicate_chunk_ids),
        ("question IDs", duplicate_question_ids), ("questions", duplicate_questions),
    ):
        if values:
            errors.append(f"duplicate {label}: {values}")
    known_documents, known_chunks = set(manifest_ids), set(chunk_ids)
    invalid_ground_truth: list[str] = []
    for index, sample in enumerate(dataset.samples):
        sample_name = sample.question_id or f"sample[{index}]"
        missing_documents = sorted(set(sample.relevant_document_ids) - known_documents)
        missing_chunks = sorted(set(sample.relevant_chunk_ids) - known_chunks)
        if missing_documents or missing_chunks:
            invalid_ground_truth.append(
                f"{sample_name}: missing documents={missing_documents}, chunks={missing_chunks}"
            )
    errors.extend(invalid_ground_truth)
    chunks_per_document = Counter(str(document.metadata["document_id"]) for document in documents)
    distributions = {
        "category": dict(sorted(Counter(sample.category or "unspecified" for sample in dataset.samples).items())),
        "query_type": dict(sorted(Counter(sample.query_type for sample in dataset.samples).items())),
        "difficulty": dict(sorted(Counter(sample.difficulty for sample in dataset.samples).items())),
    }
    return {
        "valid": not errors, "errors": errors, "dataset_name": dataset.name,
        "dataset_version": dataset.version, "benchmark_type": dataset.benchmark_type,
        "document_count": len(dataset.corpus), "chunk_count": len(documents),
        "question_count": len(dataset.samples),
        "multi_chunk_document_count": sum(count > 1 for count in chunks_per_document.values()),
        "multi_document_question_count": sum(len(sample.relevant_document_ids) > 1 for sample in dataset.samples),
        "duplicate_content_hash_count": len(duplicate_content_hashes),
        "distributions": distributions, "corpus_fingerprint": corpus_fingerprint(documents),
        "chunking": {"chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
                     "separators": list(settings.separators)},
        "manual_review_notes": [
            "Validator proves referential integrity, not semantic correctness of labels.",
            "Synthetic facts and multi-document relevance should still receive human review.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    try:
        report = validate_dataset(args.dataset)
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Dataset: {report['dataset_name']} v{report['dataset_version']}")
        print(f"Documents/chunks/questions: {report['document_count']}/{report['chunk_count']}/{report['question_count']}")
        print(f"Valid: {report['valid']}")
        for error in report["errors"]:
            print(f"ERROR: {error}")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
