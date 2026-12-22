"""Run reproducible retrieval-only benchmarks and export JSON/CSV reports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from langchain_core.documents import Document

from rag.config_data import PROJECT_ROOT, settings
from rag.evaluation.metrics import (
    hit_rate_at_k,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)
from rag.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationSample:
    """One query and its human-labelled relevant document or chunk IDs."""

    question: str
    relevant_document_ids: tuple[str, ...]
    relevant_chunk_ids: tuple[str, ...] = ()
    category: str | None = None
    evaluation_level: str = "document"
    question_id: str | None = None
    query_type: str = "unspecified"
    difficulty: str = "unspecified"

    @property
    def relevant_ids(self) -> tuple[str, ...]:
        return (
            self.relevant_chunk_ids
            if self.evaluation_level == "chunk"
            else self.relevant_document_ids
        )


@dataclass(frozen=True)
class EvaluationDataset:
    """Validated retrieval benchmark metadata and samples."""

    name: str
    benchmark_type: str
    evaluation_level: str
    samples: tuple[EvaluationSample, ...]
    description: str = ""
    corpus: tuple[dict[str, Any], ...] = ()
    version: str = "unspecified"


def _string_ids(value: Any, field_name: str, sample_index: int) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"samples[{sample_index}].{field_name} must be a list of strings")
    return tuple(dict.fromkeys(item for item in value if item))


def load_dataset(path: Path | str) -> EvaluationDataset:
    """Load and validate a JSON evaluation dataset."""
    dataset_path = Path(path)
    try:
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"dataset not found: {dataset_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"dataset is not valid JSON: {dataset_path}") from exc

    if not isinstance(payload, dict):
        raise ValueError("dataset root must be a JSON object")
    name = payload.get("name")
    benchmark_type = payload.get("benchmark_type")
    default_level = payload.get("evaluation_level", "document")
    raw_samples = payload.get("samples")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("dataset name must be a non-empty string")
    if benchmark_type not in {"synthetic", "real"}:
        raise ValueError("benchmark_type must be 'synthetic' or 'real'")
    if default_level not in {"document", "chunk"}:
        raise ValueError("evaluation_level must be 'document' or 'chunk'")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise ValueError("samples must be a non-empty list")

    samples: list[EvaluationSample] = []
    for index, raw_sample in enumerate(raw_samples):
        if not isinstance(raw_sample, dict):
            raise ValueError(f"samples[{index}] must be an object")
        question = raw_sample.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"samples[{index}].question must be a non-empty string")
        level = raw_sample.get("evaluation_level", default_level)
        if level not in {"document", "chunk"}:
            raise ValueError(f"samples[{index}].evaluation_level is invalid")
        document_ids = _string_ids(
            raw_sample.get("relevant_document_ids", []),
            "relevant_document_ids",
            index,
        )
        chunk_ids = _string_ids(
            raw_sample.get("relevant_chunk_ids", []),
            "relevant_chunk_ids",
            index,
        )
        relevant_ids = chunk_ids if level == "chunk" else document_ids
        if not relevant_ids:
            raise ValueError(f"samples[{index}] has empty Ground Truth for {level} evaluation")
        samples.append(
            EvaluationSample(
                question=question,
                relevant_document_ids=document_ids,
                relevant_chunk_ids=chunk_ids,
                category=raw_sample.get("category"),
                evaluation_level=level,
                question_id=raw_sample.get("question_id"),
                query_type=str(raw_sample.get("query_type", "unspecified")),
                difficulty=str(raw_sample.get("difficulty", "unspecified")),
            )
        )

    corpus = payload.get("corpus", [])
    if not isinstance(corpus, list):
        raise ValueError("corpus must be a list when provided")
    return EvaluationDataset(
        name=name,
        benchmark_type=benchmark_type,
        evaluation_level=default_level,
        samples=tuple(samples),
        description=str(payload.get("description", "")),
        corpus=tuple(corpus),
        version=str(payload.get("version", "unspecified")),
    )


def extract_ranked_ids(
    documents: Sequence[Document],
) -> tuple[list[str], list[str], list[str], list[str], list[str | None]]:
    """Extract ranked IDs, fingerprints, and warnings without changing ranks."""
    document_ids: list[str] = []
    chunk_ids: list[str] = []
    chroma_ids: list[str] = []
    fingerprints: list[str] = []
    warnings: list[str | None] = []
    for rank, document in enumerate(documents, start=1):
        metadata = document.metadata or {}
        document_id = metadata.get("document_id")
        chunk_index = metadata.get("chunk_index")
        fingerprints.append(
            hashlib.sha256(document.page_content.encode("utf-8")).hexdigest()[:16]
        )
        chroma_ids.append(str(metadata.get("chunk_id", f"__unknown_chroma_id_at_rank_{rank}__")))
        if document_id is None:
            document_ids.append(f"__missing_document_id_at_rank_{rank}__")
            chunk_ids.append(f"__missing_chunk_id_at_rank_{rank}__")
            source = metadata.get("source", "unknown")
            warnings.append(f"rank {rank} (source={source}) has no document_id")
            continue
        document_id = str(document_id)
        document_ids.append(document_id)
        if chunk_index is None:
            chunk_ids.append(f"__missing_chunk_id_at_rank_{rank}__")
            warnings.append(f"rank {rank} (document_id={document_id}) has no chunk_index")
        else:
            chunk_ids.append(f"{document_id}:{chunk_index}")
            warnings.append(None)
    return document_ids, chunk_ids, chroma_ids, fingerprints, warnings


def validate_indexed_corpus(
    dataset: EvaluationDataset,
    vector_store: Any,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Validate manifest coverage and, in strict mode, Collection isolation."""
    required_ids = {
        str(item["document_id"])
        for item in dataset.corpus
        if isinstance(item, dict) and item.get("document_id")
    }
    if not required_ids:
        return {"required_document_ids": [], "record_count": 0}
    payload = vector_store.get(include=["metadatas", "documents"])
    metadatas = payload.get("metadatas", [])
    indexed_ids = {
        str(metadata["document_id"])
        for metadata in metadatas
        if metadata and metadata.get("document_id")
    }
    missing_ids = sorted(required_ids - indexed_ids)
    extra_ids = sorted(indexed_ids - required_ids)
    metadata_errors: list[str] = []
    chunk_ids: list[str] = []
    for index, metadata in enumerate(metadatas):
        if not metadata:
            metadata_errors.append(f"record {index} has no metadata")
            continue
        missing_fields = [
            field
            for field in ("document_id", "chunk_index", "source")
            if field not in metadata
        ]
        if missing_fields:
            metadata_errors.append(
                f"record {index} is missing {', '.join(missing_fields)}"
            )
        if metadata.get("document_id") and "chunk_index" in metadata:
            chunk_ids.append(f"{metadata['document_id']}:{metadata['chunk_index']}")

    duplicate_chunk_ids = sorted(
        {chunk_id for chunk_id in chunk_ids if chunk_ids.count(chunk_id) > 1}
    )
    errors = []
    if missing_ids:
        errors.append(f"missing document IDs: {', '.join(missing_ids)}")
    if strict and extra_ids:
        errors.append(f"manifest-external document IDs: {', '.join(extra_ids)}")
    if strict and metadata_errors:
        errors.append("metadata errors: " + "; ".join(metadata_errors))
    if strict and duplicate_chunk_ids:
        errors.append(f"duplicate chunk IDs: {', '.join(duplicate_chunk_ids)}")
    if errors:
        raise ValueError("Benchmark Collection preflight failed: " + " | ".join(errors))
    return {
        "required_document_ids": sorted(required_ids),
        "indexed_document_ids": sorted(indexed_ids),
        "extra_document_ids": extra_ids,
        "record_count": len(payload.get("ids", [])),
        "metadata_error_count": len(metadata_errors),
        "duplicate_chunk_ids": duplicate_chunk_ids,
    }


def evaluate_dataset(
    dataset: EvaluationDataset,
    retriever_factory: Callable[[int], Any],
    top_ks: Sequence[int],
    *,
    embedding_model: str,
    collection_name: str,
    retrieval_method: str = "chroma_similarity",
    run_config: dict[str, Any] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate quality from one max-k retrieval per query.

    The measured duration belongs to the max-k quality query. It is deliberately
    not reported as independent per-k latency.
    """
    unique_top_ks = list(dict.fromkeys(top_ks))
    if not unique_top_ks or any(k <= 0 for k in unique_top_ks):
        raise ValueError("top_ks must contain positive integers")

    max_k = max(unique_top_ks)
    retriever = retriever_factory(max_k)
    ranked_results: list[dict[str, Any]] = []
    for sample in dataset.samples:
        started_at = clock()
        documents = retriever.invoke(sample.question)
        max_k_latency_ms = (clock() - started_at) * 1000
        if not isinstance(documents, list) or not all(
            isinstance(document, Document) for document in documents
        ):
            raise TypeError("retriever.invoke() must return list[Document]")
        if len(documents) > max_k:
            documents = documents[:max_k]
        (
            document_ids,
            chunk_ids,
            chroma_ids,
            fingerprints,
            warnings,
        ) = extract_ranked_ids(documents)
        ranked_results.append(
            {
                "sample": sample,
                "document_ids": document_ids,
                "chunk_ids": chunk_ids,
                "chroma_ids": chroma_ids,
                "fingerprints": fingerprints,
                "warnings": warnings,
                "max_k_query_latency_ms": max_k_latency_ms,
            }
        )

    result_rows: list[dict[str, Any]] = []
    experiments: list[dict[str, Any]] = []
    for top_k in unique_top_ks:
        experiment_rows: list[dict[str, Any]] = []
        for ranked in ranked_results:
            sample = ranked["sample"]
            document_ids = ranked["document_ids"][:top_k]
            chunk_ids = ranked["chunk_ids"][:top_k]
            retrieved_ids = (
                chunk_ids if sample.evaluation_level == "chunk" else document_ids
            )
            row = {
                "question": sample.question,
                "category": sample.category or "",
                "question_id": sample.question_id or "",
                "query_type": sample.query_type,
                "difficulty": sample.difficulty,
                "evaluation_level": sample.evaluation_level,
                "top_k": top_k,
                "retrieved_document_ids": document_ids,
                "retrieved_chunk_ids": chunk_ids,
                "retrieved_chroma_ids": ranked["chroma_ids"][:top_k],
                "retrieved_content_fingerprints": ranked["fingerprints"][:top_k],
                "relevant_document_ids": list(sample.relevant_document_ids),
                "relevant_chunk_ids": list(sample.relevant_chunk_ids),
                "recall": recall_at_k(retrieved_ids, sample.relevant_ids, top_k),
                "hit": hit_rate_at_k(retrieved_ids, sample.relevant_ids, top_k),
                "reciprocal_rank": reciprocal_rank(
                    retrieved_ids, sample.relevant_ids, top_k
                ),
                "latency_ms": None,
                "max_k_query_latency_ms": ranked["max_k_query_latency_ms"],
                "metadata_warnings": [
                    warning
                    for warning in ranked["warnings"][:top_k]
                    if warning is not None
                ],
            }
            experiment_rows.append(row)
            result_rows.append(row)

        experiments.append(
            {
                "top_k": top_k,
                "recall_at_k": sum(row["recall"] for row in experiment_rows)
                / len(experiment_rows),
                "hit_rate_at_k": sum(row["hit"] for row in experiment_rows)
                / len(experiment_rows),
                "mrr": mean_reciprocal_rank(
                    row["reciprocal_rank"] for row in experiment_rows
                ),
                "average_latency_ms": None,
                "latency_status": "not_measured_for_individual_top_k",
                "metadata_warning_count": sum(
                    len(row["metadata_warnings"]) for row in experiment_rows
                ),
            }
        )

    summary = {
        "evaluation_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_name": dataset.name,
        "dataset_size": len(dataset.samples),
        "dataset_version": dataset.version,
        "benchmark_type": dataset.benchmark_type,
        "synthetic_benchmark": dataset.benchmark_type == "synthetic",
        "evaluation_level": dataset.evaluation_level,
        "embedding_model": embedding_model,
        "collection_name": collection_name,
        "retrieval_method": retrieval_method,
        "run_config": run_config or {},
        "top_k": unique_top_ks,
        "retrieval_quality_evaluation": {
            "strategy": "single_max_k_query_then_slice_original_ranking",
            "query_top_k": max_k,
            "average_max_k_query_latency_ms": sum(
                ranked["max_k_query_latency_ms"] for ranked in ranked_results
            )
            / len(ranked_results),
        },
        "retrieval_latency_benchmark": {
            "status": "not_run",
            "reason": "Independent per-k latency requires warmups and repeated trials.",
        },
        "experiments": experiments,
    }
    for dimension in ("category", "query_type", "difficulty"):
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in result_rows:
            grouped.setdefault(str(row[dimension] or "unspecified"), []).append(row)
        summary[f"metrics_by_{dimension}"] = {
            value: {
                str(top_k): {
                    "sample_count": len([row for row in rows if row["top_k"] == top_k]),
                    "recall": sum(row["recall"] for row in rows if row["top_k"] == top_k)
                    / len([row for row in rows if row["top_k"] == top_k]),
                    "hit_rate": sum(row["hit"] for row in rows if row["top_k"] == top_k)
                    / len([row for row in rows if row["top_k"] == top_k]),
                    "mrr": sum(row["reciprocal_rank"] for row in rows if row["top_k"] == top_k)
                    / len([row for row in rows if row["top_k"] == top_k]),
                }
                for top_k in unique_top_ks
            }
            for value, rows in sorted(grouped.items())
        }
    return summary, result_rows


def write_reports(
    summary: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    output_root: Path | str,
    run_id: str | None = None,
) -> Path:
    """Write one immutable benchmark run directory containing JSON and CSV."""
    root = Path(output_root)
    identifier = run_id or (
        datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
        + "_"
        + uuid.uuid4().hex[:8]
    )
    run_directory = root / identifier
    run_directory.mkdir(parents=True, exist_ok=False)

    (run_directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    fieldnames = [
        "question",
        "question_id",
        "category",
        "query_type",
        "difficulty",
        "evaluation_level",
        "top_k",
        "retrieved_document_ids",
        "retrieved_chunk_ids",
        "retrieved_chroma_ids",
        "retrieved_content_fingerprints",
        "relevant_document_ids",
        "relevant_chunk_ids",
        "recall",
        "hit",
        "reciprocal_rank",
        "latency_ms",
        "max_k_query_latency_ms",
        "metadata_warnings",
    ]
    with (run_directory / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serialized = dict(row)
            for field in (
                "retrieved_document_ids",
                "retrieved_chunk_ids",
                "retrieved_chroma_ids",
                "retrieved_content_fingerprints",
                "relevant_document_ids",
                "relevant_chunk_ids",
                "metadata_warnings",
            ):
                serialized[field] = json.dumps(serialized[field], ensure_ascii=False)
            writer.writerow(serialized)
    with (run_directory / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        fieldnames = ["retrieval_method", "top_k", "recall_at_k", "hit_rate_at_k", "mrr",
                      "average_latency_ms", "latency_status"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for experiment in summary["experiments"]:
            writer.writerow({"retrieval_method": summary["retrieval_method"], **{
                key: experiment.get(key) for key in fieldnames if key != "retrieval_method"
            }})
    return run_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate DocPilot retrieval quality.")
    parser.add_argument("--dataset", required=True, type=Path, help="Evaluation JSON path")
    parser.add_argument(
        "--retrieval-method", choices=("dense", "bm25", "hybrid"), default="dense",
        help="Retriever under test; BM25 is fully offline",
    )
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--dense-candidate-k", type=int, default=20)
    parser.add_argument("--bm25-candidate-k", type=int, default=20)
    parser.add_argument(
        "--top-k",
        nargs="+",
        type=int,
        default=[1, 3, 5],
        help="Top-k values to compare",
    )
    parser.add_argument(
        "--collection-name",
        default=None,
        help="Chroma Collection to evaluate (default: configured business Collection)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "reports",
        help="Parent directory for timestamped reports",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. A real run requires an embedding API credential."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.retrieval_method in {"dense", "hybrid"} and not settings.dashscope_api_key:
        parser.exit(
            2,
            "error: DASHSCOPE_API_KEY is required for a real retrieval benchmark. "
            "Unit tests use a Fake Retriever and require no API key.\n",
        )

    try:
        dataset = load_dataset(args.dataset)
        collection_name = args.collection_name or settings.collection_name
        from rag.retrieval.bm25_retriever import BM25Retriever, ChineseMixedTokenizer
        from rag.retrieval.corpus import build_corpus_documents, corpus_fingerprint
        from rag.retrieval.hybrid_retriever import HybridRetriever
        corpus_documents = build_corpus_documents(dataset)
        collection_preflight: dict[str, Any] = {"status": "not_required_for_offline_bm25"}
        tokenizer = ChineseMixedTokenizer()
        run_config = {
            "tokenizer": tokenizer.name,
            "corpus_fingerprint": corpus_fingerprint(corpus_documents),
            "chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
        }
        if args.retrieval_method == "bm25":
            retriever_factory = lambda top_k: BM25Retriever(
                corpus_documents, top_k=top_k, tokenizer=tokenizer
            )
            embedding_model = "not_used"
            collection_name = "offline_manifest_corpus"
        else:
            vector_service = VectorStoreService(app_settings=settings, collection_name=collection_name)
            collection_preflight = validate_indexed_corpus(
                dataset, vector_service.vector_store, strict=dataset.benchmark_type == "synthetic"
            )
            embedding_model = settings.embedding_model_name
            if args.retrieval_method == "dense":
                retriever_factory = vector_service.get_retriever
            else:
                def retriever_factory(top_k: int) -> Any:
                    dense_k = max(top_k, args.dense_candidate_k)
                    bm25_k = max(top_k, args.bm25_candidate_k)
                    return HybridRetriever(
                        vector_service.get_retriever(dense_k),
                        BM25Retriever(corpus_documents, top_k=bm25_k, tokenizer=tokenizer),
                        top_k=top_k, dense_candidate_k=dense_k,
                        bm25_candidate_k=bm25_k, rrf_k=args.rrf_k,
                    )
                run_config.update({"rrf_k": args.rrf_k,
                                   "dense_candidate_k": args.dense_candidate_k,
                                   "bm25_candidate_k": args.bm25_candidate_k})
        summary, rows = evaluate_dataset(
            dataset,
            retriever_factory,
            args.top_k,
            embedding_model=embedding_model,
            collection_name=collection_name,
            retrieval_method=args.retrieval_method,
            run_config=run_config,
        )
        summary["collection_preflight"] = collection_preflight
        report_directory = write_reports(summary, rows, args.output_dir)
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")

    warning_count = sum(
        experiment["metadata_warning_count"] for experiment in summary["experiments"]
    )
    print(f"Evaluation complete: {report_directory}")
    if warning_count:
        print(
            f"Warning: {warning_count} retrieved results lacked required metadata. "
            "Inspect results.csv before interpreting scores."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
