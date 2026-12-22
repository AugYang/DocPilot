from pathlib import Path

import pytest

from rag.config_data import PROJECT_ROOT, Settings, session_config


def test_default_paths_are_project_relative() -> None:
    configured = Settings()
    assert configured.persist_directory.is_absolute()
    assert configured.persist_directory.parent == PROJECT_ROOT
    assert session_config("abc")["configurable"]["session_id"] == "abc"


def test_invalid_chunk_settings_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Settings(chunk_size=100, chunk_overlap=100, md5_path=tmp_path / "md5")
