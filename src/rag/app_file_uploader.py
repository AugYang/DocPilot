"""Streamlit UI for adding TXT documents to the knowledge base."""

import logging

import streamlit as st

from rag.knowledge_base import KnowledgeBaseService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.title("知识库更新服务")
uploaded_file = st.file_uploader("请上传 TXT 文件", type=["txt"], accept_multiple_files=False)

if "knowledge_base_service" not in st.session_state:
    try:
        st.session_state["knowledge_base_service"] = KnowledgeBaseService()
    except Exception as exc:
        logger.exception("Unable to initialize knowledge base")
        st.error(f"知识库初始化失败：{exc}")
        st.stop()

if uploaded_file is not None:
    st.subheader(f"文件名：{uploaded_file.name}")
    st.write(f"格式：{uploaded_file.type} | 大小：{uploaded_file.size / 1024:.2f} KB")
    try:
        text = uploaded_file.getvalue().decode("utf-8")
        with st.spinner("正在载入知识库..."):
            result = st.session_state["knowledge_base_service"].upload_by_str(
                text, uploaded_file.name
            )
        st.write(result)
    except UnicodeDecodeError:
        st.error("文件不是有效的 UTF-8 文本。")
    except Exception as exc:
        logger.exception("Document upload failed")
        st.error(f"载入知识库失败：{exc}")
