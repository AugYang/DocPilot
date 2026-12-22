"""Safely plan and explicitly execute synthetic benchmark corpus indexing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import chromadb

from rag.config_data import PROJECT_ROOT, settings
from rag.evaluation.runner import EvaluationDataset, load_dataset, validate_indexed_corpus
from rag.knowledge_base import (
    KnowledgeBaseService,
    check_md5,
    collection_md5_path,
    get_string_md5,
)

DEFAULT_BENCHMARK_COLLECTION = "rag_benchmark"


@dataclass(frozen=True)
class CorpusItem:
    source: str
    path: Path
    document_id: str
    text: str


def load_corpus_items(
    dataset: EvaluationDataset,
    project_root: Path = PROJECT_ROOT,
) -> list[CorpusItem]:
    """Resolve manifest files and verify their exact content digests."""
    items: list[CorpusItem] = []
    root = project_root.resolve()
    for index, raw_item in enumerate(dataset.corpus):
        if not isinstance(raw_item, dict):
            raise ValueError(f"corpus[{index}] must be an object")
        try:
            source = str(raw_item["source"])
            relative_path = Path(str(raw_item["path"]))
            expected_id = str(raw_item["document_id"])
        except KeyError as exc:
            raise ValueError(f"corpus[{index}] is missing {exc.args[0]}") from exc
        path = (root / relative_path).resolve()
        if path != root and root not in path.parents:
            raise ValueError(f"corpus[{index}] path escapes the project root")
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise ValueError(f"corpus file not found: {path}") from exc
        actual_id = get_string_md5(text)
        if actual_id != expected_id:
            raise ValueError(
                f"corpus MD5 mismatch for {path}: expected {expected_id}, got {actual_id}"
            )
        items.append(CorpusItem(source, path, expected_id, text))
    if not items:
        raise ValueError("dataset corpus manifest is empty")
    return items


def existing_document_ids(collection_name: str) -> set[str]:
    """Read indexed document IDs without creating a missing Collection."""
    client = chromadb.PersistentClient(path=str(settings.persist_directory))
    collection_names = {collection.name for collection in client.list_collections()}
    if collection_name not in collection_names:
        return set()
    collection = client.get_collection(collection_name)
    payload = collection.get(include=["metadatas"])
    return {
        str(metadata["document_id"])
        for metadata in payload.get("metadatas", [])
        if metadata and metadata.get("document_id")
    }


def print_plan(
    items: Sequence[CorpusItem],
    target_collection: str,
    md5_path: Path,
    indexed_ids: set[str],
    printer: Callable[[str], Any] = print,
) -> list[CorpusItem]:
    """Display every target and return only documents not already indexed."""
    pending = [item for item in items if item.document_id not in indexed_ids]
    printer("DocPilot benchmark indexing plan")
    printer(f"Target Collection: {target_collection}")
    printer(f"MD5 ledger: {md5_path}")
    printer("Manifest files:")
    for item in items:
        status = "SKIP (already indexed)" if item not in pending else "PENDING"
        printer(f"  - [{status}] {item.source} ({item.document_id})")
    printer(
        f"Estimated provider work: up to {len(pending)} document embedding writes; "
        "0 query embedding calls."
    )
    return pending


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Index the isolated benchmark corpus.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--collection-name",
        default=DEFAULT_BENCHMARK_COLLECTION,
        help="Target Collection (default: rag_benchmark)",
    )
    parser.add_argument("--md5-path", type=Path, default=None)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Allow execution after an additional interactive confirmation",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.collection_name == settings.collection_name:
        parser.exit(2, "error: benchmark indexing cannot target the business Collection\n")

    try:
        dataset = load_dataset(args.dataset)
        items = load_corpus_items(dataset)
        md5_path = args.md5_path or collection_md5_path(args.collection_name, settings)
        if md5_path.resolve() == settings.md5_path.resolve():
            raise ValueError("benchmark indexing must not use the business MD5 ledger")
        indexed_ids = existing_document_ids(args.collection_name)
        pending = print_plan(items, args.collection_name, md5_path, indexed_ids)
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")

    if not args.execute:
        print("Dry run only. Re-run with --execute when you approve the provider requests.")
        return 0
    if not pending:
        print("Nothing to index; all manifest documents already exist.")
        return 0
    if not settings.dashscope_api_key:
        parser.exit(2, "error: DASHSCOPE_API_KEY is required for indexing\n")
    stale = [item.source for item in pending if check_md5(item.document_id, md5_path)]
    if stale:
        parser.exit(
            2,
            "error: MD5 ledger/Collection inconsistency for: " + ", ".join(stale) + "\n",
        )

    confirmation = input(
        f"Type the target Collection name '{args.collection_name}' to approve "
        f"up to {len(pending)} embedding writes: "
    )
    if confirmation != args.collection_name:
        parser.exit(2, "Cancelled: confirmation did not match the target Collection.\n")

    service = KnowledgeBaseService(
        app_settings=settings,
        collection_name=args.collection_name,
        md5_path=md5_path,
    )
    for item in pending:
        result = service.upload_by_str(item.text, item.source)
        print(f"{item.source}: {result}")
    validate_indexed_corpus(dataset, service.chroma, strict=True)
    print(f"Benchmark Collection ready: {args.collection_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
