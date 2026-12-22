"""JSON-backed LangChain chat message history."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Sequence

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict

from .config_data import settings

logger = logging.getLogger(__name__)
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def validate_session_id(session_id: str) -> str:
    """Reject empty IDs and path traversal before deriving a file path."""
    if not isinstance(session_id, str) or not SESSION_ID_PATTERN.fullmatch(session_id):
        raise ValueError("session_id may contain only letters, numbers, '.', '_' and '-'")
    return session_id


def get_history(session_id: str) -> "FileChatMessageHistory":
    """Create history using the centrally configured storage directory."""
    return FileChatMessageHistory(session_id, settings.chat_history_directory)


class FileChatMessageHistory(BaseChatMessageHistory):
    """Persist HumanMessage and AIMessage objects as a JSON list per session."""

    def __init__(self, session_id: str, storage_path: Path | str) -> None:
        self.session_id = validate_session_id(session_id)
        self.storage_path = Path(storage_path)
        self.file_path = self.storage_path / f"{self.session_id}.json"
        legacy_path = self.storage_path / self.session_id
        if legacy_path.exists() and not self.file_path.exists():
            self.file_path = legacy_path
        self.storage_path.mkdir(parents=True, exist_ok=True)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        payload = [message_to_dict(message) for message in [*self.messages, *messages]]
        temporary_path = self.file_path.with_suffix(f"{self.file_path.suffix}.tmp")
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
        temporary_path.replace(self.file_path)

    @property
    def messages(self) -> list[BaseMessage]:
        try:
            with self.file_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
            if not isinstance(payload, list):
                raise ValueError("chat history root must be a list")
            return messages_from_dict(payload)
        except FileNotFoundError:
            return []
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            logger.exception("Ignoring invalid chat history file: %s", self.file_path)
            return []

    def clear(self) -> None:
        self.storage_path.mkdir(parents=True, exist_ok=True)
        with self.file_path.open("w", encoding="utf-8") as file:
            json.dump([], file)
