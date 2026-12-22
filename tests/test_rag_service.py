from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from rag.file_history_store import FileChatMessageHistory
from rag.rag_service import RagService, build_prompt, format_documents


class FakeVectorService:
    def get_retriever(self):
        return RunnableLambda(
            lambda query: [Document(page_content=f"检索：{query}", metadata={"source": "fake"})]
        )


def test_prompt_contains_context_history_and_question() -> None:
    messages = build_prompt().format_messages(
        context="参考文本",
        history=[HumanMessage(content="之前的问题"), AIMessage(content="之前的回答")],
        input="当前问题",
    )
    assert [message.type for message in messages] == ["system", "human", "ai", "human"]
    assert "参考文本" in messages[0].content
    assert messages[-1].content == "当前问题"


def test_document_formatting() -> None:
    result = format_documents([Document(page_content="内容", metadata={"source": "a.txt"})])
    assert "a.txt" in result and "内容" in result
    assert "未检索到" in format_documents([])


def test_chain_initializes_and_saves_messages(tmp_path: Path) -> None:
    histories = {}

    def history_factory(session_id: str):
        return histories.setdefault(session_id, FileChatMessageHistory(session_id, tmp_path))

    model = RunnableLambda(lambda prompt: AIMessage(content="测试回答"))
    service = RagService(
        vector_service=FakeVectorService(),
        chat_model=model,
        history_factory=history_factory,
    )
    result = service.chain.invoke(
        {"input": "测试问题"},
        config={"configurable": {"session_id": "test-session"}},
    )
    assert result == "测试回答"
    assert [message.type for message in histories["test-session"].messages] == ["human", "ai"]
