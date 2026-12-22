"""Retrieval-augmented chat chain with file-backed conversation history."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI

from .config_data import Settings, settings
from .file_history_store import get_history
from .vector_store import VectorStoreService


def format_documents(documents: list[Document]) -> str:
    """Format retrieved documents into compact, source-aware prompt context."""
    if not documents:
        return "未检索到相关参考资料。"
    parts = []
    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "未知来源")
        parts.append(f"[资料 {index}｜来源：{source}]\n{document.page_content}")
    return "\n\n".join(parts)


def build_prompt() -> ChatPromptTemplate:
    """Build the testable RAG prompt with context, history, and current question."""
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是 DocPilot 智能知识库助手。请优先依据下面的知识库参考资料回答。"
                "不要编造参考资料中不存在的事实；资料不足时明确说明“参考资料不足”，"
                "并指出还需要什么信息。可以结合对话历史理解指代和上下文。"
                "回答使用简洁、专业的中文。\n\n知识库参考资料：\n{context}",
            ),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )


class RagService:
    """Compose retrieval, prompting, generation, parsing, and message history."""

    def __init__(
        self,
        app_settings: Settings = settings,
        vector_service: VectorStoreService | None = None,
        chat_model: Any | None = None,
        history_factory: Any = get_history,
    ) -> None:
        self.settings = app_settings
        self.vector_service = vector_service or VectorStoreService(app_settings=app_settings)
        self.prompt_template = build_prompt()
        if chat_model is None:
            if not self.settings.dashscope_api_key:
                raise ValueError("DASHSCOPE_API_KEY is required to initialize RagService")
            chat_model = ChatOpenAI(
                model=self.settings.chat_model_name,
                api_key=self.settings.dashscope_api_key,
                base_url=self.settings.dashscope_base_url,
                streaming=True,
            )
        self.chat_model = chat_model
        self.history_factory = history_factory
        self.chain = self._get_chain()

    def _get_chain(self) -> RunnableWithMessageHistory:
        retriever = self.vector_service.get_retriever()
        retrieval_chain = (
            {
                "context": RunnableLambda(lambda value: value["input"])
                | retriever
                | RunnableLambda(format_documents),
                "input": RunnablePassthrough(),
            }
            | RunnableLambda(
                lambda value: {
                    "input": value["input"]["input"],
                    "history": value["input"].get("history", []),
                    "context": value["context"],
                }
            )
            | self.prompt_template
            | self.chat_model
            | StrOutputParser()
        )
        return RunnableWithMessageHistory(
            retrieval_chain,
            self.history_factory,
            input_messages_key="input",
            history_messages_key="history",
        )
