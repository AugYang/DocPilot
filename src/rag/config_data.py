"""Central application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, str(default))
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _env_path(name: str, default: str) -> Path:
    path = Path(os.getenv(name, default)).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """Runtime settings for models, retrieval, storage, and text splitting."""

    dashscope_api_key: str | None = field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY"))
    dashscope_base_url: str = field(default_factory=lambda: os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    chat_model_name: str = field(default_factory=lambda: os.getenv("CHAT_MODEL_NAME", "qwen4-max"))
    embedding_provider: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "dashscope"))
    embedding_model_name: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-v4"))
    persist_directory: Path = field(default_factory=lambda: _env_path("CHROMA_PERSIST_DIRECTORY", "chroma_db"))
    collection_name: str = field(default_factory=lambda: os.getenv("CHROMA_COLLECTION_NAME", "rag"))
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 100))
    retrieval_top_k: int = field(default_factory=lambda: _env_int("RETRIEVAL_TOP_K", 2))
    chat_history_directory: Path = field(default_factory=lambda: _env_path("CHAT_HISTORY_DIRECTORY", "chat_history"))
    md5_path: Path = field(default_factory=lambda: _env_path("MD5_RECORD_PATH", "md5.text"))
    sqlite_path: Path = field(default_factory=lambda: _env_path("SQLITE_PATH", "data/docpilot.db"))
    api_base_url: str = field(default_factory=lambda: os.getenv("DOCPILOT_API_URL", "http://localhost:8000"))
    sqlite_path: Path = field(default_factory=lambda: _env_path("SQLITE_PATH", "data/docpilot.db"))
    api_base_url: str = field(default_factory=lambda: os.getenv("DOCPILOT_API_URL", "http://localhost:8000"))
    separators: tuple[str, ...] = ("\n\n", "\n", ".", "!", "?", "。", "！", "？", " ", "")

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be greater than zero")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be between zero and CHUNK_SIZE")
        if self.retrieval_top_k <= 0:
            raise ValueError("RETRIEVAL_TOP_K must be greater than zero")


settings = Settings()

# Compatibility aliases for existing imports.
md5_path = settings.md5_path
collection_name = settings.collection_name
persist_directory = settings.persist_directory
chunk_size = settings.chunk_size
chunk_overlap = settings.chunk_overlap
separators = list(settings.separators)
retrieval_top_k = settings.retrieval_top_k
embedding_model_name = settings.embedding_model_name
chat_model_name = settings.chat_model_name
chat_history_directory = settings.chat_history_directory


def session_config(session_id: str = "user_001") -> dict[str, dict[str, str]]:
    """Return LangChain configuration for one conversation session."""
    return {"configurable": {"session_id": session_id}}
