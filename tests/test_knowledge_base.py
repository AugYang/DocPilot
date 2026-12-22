from pathlib import Path
from unittest.mock import Mock

import pytest

from rag.config_data import Settings
from rag.knowledge_base import (
    KnowledgeBaseService,
    check_md5,
    collection_md5_path,
    get_string_md5,
)


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        persist_directory=tmp_path / "chroma",
        chat_history_directory=tmp_path / "history",
        md5_path=tmp_path / "md5.txt",
        chunk_size=20,
        chunk_overlap=5,
    )


def test_md5_is_stable() -> None:
    assert get_string_md5("DocPilot") == "80ead8651dbc20a2ad85580639444dd6"


def test_split_text_and_metadata(tmp_path: Path) -> None:
    store = Mock()
    service = KnowledgeBaseService(make_settings(tmp_path), vector_store=store)
    text = "第一段内容。第二段内容。第三段内容。" * 3

    assert len(service.split_text(text)) > 1
    assert service.upload_by_str(text, "guide.txt").startswith("[成功]")

    kwargs = store.add_texts.call_args.kwargs
    assert len(kwargs["texts"]) == len(kwargs["metadatas"]) == len(kwargs["ids"])
    assert [item["chunk_index"] for item in kwargs["metadatas"]] == list(
        range(len(kwargs["texts"]))
    )
    assert {item["source"] for item in kwargs["metadatas"]} == {"guide.txt"}
    assert all(item["document_id"] == get_string_md5(text) for item in kwargs["metadatas"])
    assert all(item["chunk_id"] in kwargs["ids"] for item in kwargs["metadatas"])


def test_duplicate_upload_is_skipped(tmp_path: Path) -> None:
    store = Mock()
    service = KnowledgeBaseService(make_settings(tmp_path), vector_store=store)
    assert service.upload_by_str("unique content", "one.txt").startswith("[成功]")
    assert service.upload_by_str("unique content", "two.txt").startswith("[跳过]")
    store.add_texts.assert_called_once()


def test_failed_index_does_not_record_md5(tmp_path: Path) -> None:
    store = Mock()
    store.add_texts.side_effect = RuntimeError("index failed")
    configured = make_settings(tmp_path)
    service = KnowledgeBaseService(configured, vector_store=store)

    with pytest.raises(RuntimeError):
        service.upload_by_str("will fail", "broken.txt")
    assert not check_md5(get_string_md5("will fail"), configured.md5_path)


def test_empty_text_is_not_indexed(tmp_path: Path) -> None:
    store = Mock()
    service = KnowledgeBaseService(make_settings(tmp_path), vector_store=store)
    assert service.upload_by_str("   ", "empty.txt").startswith("[失败]")
    store.add_texts.assert_not_called()


def test_collection_md5_ledgers_are_isolated(tmp_path: Path) -> None:
    configured = make_settings(tmp_path)
    business_store = Mock()
    benchmark_store = Mock()
    business = KnowledgeBaseService(configured, vector_store=business_store)
    benchmark = KnowledgeBaseService(
        configured,
        vector_store=benchmark_store,
        collection_name="rag_benchmark",
    )

    assert business.md5_path == configured.md5_path
    assert benchmark.md5_path == tmp_path / "md5.rag_benchmark.text"
    assert collection_md5_path(configured.collection_name, configured) == configured.md5_path
    assert business.upload_by_str("same content", "business.txt").startswith("[成功]")
    assert benchmark.upload_by_str("same content", "benchmark.txt").startswith("[成功]")
    business_store.add_texts.assert_called_once()
    benchmark_store.add_texts.assert_called_once()


def test_non_default_collection_cannot_reuse_business_md5_path(tmp_path: Path) -> None:
    configured = make_settings(tmp_path)
    with pytest.raises(ValueError, match="independent md5_path"):
        KnowledgeBaseService(
            configured,
            vector_store=Mock(),
            collection_name="rag_benchmark",
            md5_path=configured.md5_path,
        )
