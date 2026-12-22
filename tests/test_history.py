from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from rag.file_history_store import FileChatMessageHistory


def test_messages_round_trip(tmp_path: Path) -> None:
    history = FileChatMessageHistory("session-1", tmp_path)
    history.add_messages([HumanMessage(content="你好"), AIMessage(content="你好！")])

    restored = FileChatMessageHistory("session-1", tmp_path).messages
    assert [message.type for message in restored] == ["human", "ai"]
    assert [message.content for message in restored] == ["你好", "你好！"]


def test_corrupt_history_is_ignored(tmp_path: Path) -> None:
    (tmp_path / "broken.json").write_text("{bad json", encoding="utf-8")
    assert FileChatMessageHistory("broken", tmp_path).messages == []


def test_unsafe_session_id_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        FileChatMessageHistory("../escape", tmp_path)
