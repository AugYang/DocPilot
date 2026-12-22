"""Streamlit chat UI for DocPilot."""

import logging
import uuid

import streamlit as st

from rag.config_data import session_config
from rag.file_history_store import get_history
from rag.rag_service import RagService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.title("智能客服")
st.divider()

if "session_id" not in st.session_state:
    st.session_state["session_id"] = uuid.uuid4().hex
if "rag" not in st.session_state:
    try:
        st.session_state["rag"] = RagService()
    except Exception as exc:
        logger.exception("Unable to initialize RAG service")
        st.error(f"服务初始化失败：{exc}")
        st.stop()

history = get_history(st.session_state["session_id"])
if not history.messages:
    st.chat_message("assistant").write("你好，有什么可以帮助你？")
else:
    for message in history.messages:
        role = "assistant" if message.type == "ai" else "user"
        st.chat_message(role).write(message.content)

question = st.chat_input("请输入你的问题")
if question:
    st.chat_message("user").write(question)
    chunks: list[str] = []

    def capture(stream):
        for chunk in stream:
            chunks.append(chunk)
            yield chunk

    try:
        stream = st.session_state["rag"].chain.stream(
            {"input": question},
            config=session_config(st.session_state["session_id"]),
        )
        with st.chat_message("assistant"):
            st.write_stream(capture(stream))
    except Exception as exc:
        logger.exception("RAG request failed")
        st.error(f"回答生成失败：{exc}")
