from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from rag.config_data import Settings
from rag.vector_store import VectorStoreService


def test_retriever_accepts_per_run_top_k(tmp_path: Path) -> None:
    vector_store = Mock()
    service = VectorStoreService(
        embedding=Mock(),
        app_settings=Settings(persist_directory=tmp_path / "chroma"),
        vector_store=vector_store,
    )

    service.get_retriever(top_k=5)

    vector_store.as_retriever.assert_called_once_with(
        search_type="similarity",
        search_kwargs={"k": 5},
    )


def test_retriever_rejects_invalid_top_k(tmp_path: Path) -> None:
    service = VectorStoreService(
        embedding=Mock(),
        app_settings=Settings(persist_directory=tmp_path / "chroma"),
        vector_store=Mock(),
    )
    with pytest.raises(ValueError, match="top_k"):
        service.get_retriever(top_k=0)


def test_collection_name_override_and_default_are_backward_compatible(
    tmp_path: Path,
) -> None:
    configured = Settings(
        persist_directory=tmp_path / "chroma",
        collection_name="rag",
    )
    with patch("rag.vector_store.Chroma") as chroma:
        default_service = VectorStoreService(embedding=Mock(), app_settings=configured)
        benchmark_service = VectorStoreService(
            embedding=Mock(),
            app_settings=configured,
            collection_name="rag_benchmark",
        )

    assert default_service.collection_name == "rag"
    assert benchmark_service.collection_name == "rag_benchmark"
    assert chroma.call_args_list[0].kwargs["collection_name"] == "rag"
    assert chroma.call_args_list[1].kwargs["collection_name"] == "rag_benchmark"
