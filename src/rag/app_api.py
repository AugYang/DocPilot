"""Streamlit frontend backed by the DocPilot FastAPI service."""
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import uuid
from urllib.parse import quote

import httpx
import streamlit as st

from rag.config_data import settings

st.set_page_config(page_title="DocPilot", page_icon=":material/description:", layout="wide")
st.html(Path(__file__).with_name("docpilot.css"))
state = st.session_state


def new_chat():
    try:
        response = httpx.post(f"{settings.api_base_url}/sessions", timeout=10)
        state.session_id = response.raise_for_status().json()["id"]
    except (httpx.HTTPError, ValueError, KeyError):
        state.session_error = "新建失败，当前对话已保留。请检查后端服务。"
        return
    state.messages = []
    state.page = "知识问答"
    state.pop("chat_error", None)
    state.created_chat = True


def switch_chat():
    selected = state.history
    if selected == state.session_id:
        return
    try:
        path = f"{settings.api_base_url}/sessions/{quote(selected, safe='')}/messages"
        rows = httpx.get(path, timeout=10).raise_for_status().json()["items"]
        messages = [{"role": "user" if row["role"] == "human" else "assistant",
                     "content": row["content"], "sources": json.loads(row["sources_json"])}
                    for row in rows]
    except (httpx.HTTPError, ValueError, KeyError):
        state.history = state.session_id
        state.session_error = "历史对话加载失败，请重试。"
        return
    state.session_id = selected
    state.messages = messages
    state.pop("chat_error", None)


def session_picker():
    try:
        sessions = httpx.get(f"{settings.api_base_url}/sessions", timeout=10).raise_for_status().json()["items"]
    except (httpx.HTTPError, ValueError, KeyError):
        st.caption("历史对话暂不可用")
        return
    labels = {s["id"]: f"{s['title'] or '新对话'}  ·  {s['updated_at'][5:16].replace('T', ' ')}  ·  {s['id'][:8]}"
              for s in sessions}
    labels.setdefault(state.session_id, "开始对话")
    state.history = state.session_id
    st.selectbox("历史对话", list(labels), format_func=labels.get, key="history",
                 on_change=switch_chat, icon=":material/history:", label_visibility="collapsed")


if "session_id" not in state:
    # Opening the page creates a draft only. Explicit new chats are saved immediately.
    state.session_id = uuid.uuid4().hex
    state.messages = []
    state.page = "知识问答"

with st.container(key="nav", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
    st.html('<div class="brand">DocPilot</div>', width="content")
    page = st.segmented_control("页面", ["知识问答", "文档管理"], key="page",
                                required=True, label_visibility="collapsed")
    st.button("新对话", icon=":material/edit_square:", on_click=new_chat, key="new")

if "session_error" in state:
    st.error(state.pop("session_error"))
if state.pop("created_chat", False):
    st.toast("已创建新对话 · " + state.session_id[:8])

try:
    items = httpx.get(f"{settings.api_base_url}/documents", timeout=10).raise_for_status().json()["items"]
except (httpx.HTTPError, ValueError, KeyError):
    items = None
    st.warning("暂时无法连接知识库，请检查 DocPilot 后端服务。")

count = sum(item["status"] == "active" for item in items or [])


def show_message(message):
    user = message["role"] == "user"
    with st.chat_message(message["role"], avatar=":material/person:" if user else ":material/auto_awesome:"):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("参考片段"):
                for source in message["sources"]:
                    st.text(source["source"])
                    st.caption(source["content"])


def chat():
    session_picker()
    empty = not state.messages
    if empty:
        art = b64encode(Path(__file__).with_name("welcome.svg").read_bytes()).decode()
        st.html(f"""<div class="hero">
            <img alt="" src="data:image/svg+xml;base64,{art}">
            <h1>想了解什么？</h1>
            <p>从你的文档中查找答案、梳理思路，探索更多细节。</p>
            </div>""")
    for message in state.messages:
        show_message(message)
    # Reserve the next turn above the input before reading the submitted question.
    turn = st.container()
    if "chat_error" in state:
        turn.error(state.pop("chat_error"))
    question = st.chat_input("询问你的知识库…", key="question_" + state.session_id)
    if empty:
        with st.container(horizontal=True, horizontal_alignment="center", key="ideas", gap="small"):
            for title, icon, prompt in [
                ("总结要点", "notes", "请总结知识库中文档的主要内容，列出关键要点。"),
                ("解释概念", "lightbulb", "请找出文档中的核心概念，并用通俗的语言逐一解释。"),
                ("生成提纲", "account_tree", "请根据文档内容整理一份分层的学习提纲。"),
            ]:
                if st.button(title, icon=f":material/{icon}:", disabled=not count):
                    question = prompt
        if items is not None:
            hint = f"已索引 {count} 份文档" if count else "前往「文档管理」上传第一份文档"
            st.html(f'<div class="hint">{hint}</div>')
    if question:
        message = {"role": "user", "content": question}
        state.messages.append(message)
        with turn:
            show_message(message)
        try:
            with turn, st.spinner("正在查找相关内容…"):
                payload = httpx.post(f"{settings.api_base_url}/chat", json={
                    "query": question, "session_id": state.session_id,
                    "mode": "hybrid_rerank", "candidate_k": 10, "top_k": 3,
                }, timeout=120).raise_for_status().json()
            state.messages.append({"role": "assistant", "content": payload["answer"],
                                   "sources": payload.get("sources", [])})
        except (httpx.HTTPError, ValueError, KeyError):
            state.chat_error = "暂时无法生成回答，请检查知识库和聊天服务后重试。"
        st.rerun()


def clear_delete():
    state.pop("pending_delete", None)


@st.dialog("从知识库删除文档？", on_dismiss=clear_delete)
def confirm_delete(document_id, filename):
    st.text(filename)
    st.caption("将移除文档索引和去重记录。电脑上的原文件和历史对话中的引用会保留。")
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("取消"):
            clear_delete()
            st.rerun()
        if st.button("确认删除", key="confirm_delete", type="primary"):
            try:
                httpx.delete(f"{settings.api_base_url}/documents/{document_id}", timeout=30).raise_for_status()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 404:
                    st.error("删除未完成，请刷新列表后重试。")
                    return
            except httpx.HTTPError:
                st.error("暂时无法确认删除结果，请刷新列表查看。")
                return
            state.deleted = filename
            clear_delete()
            st.rerun()


def library():
    st.html('<div class="library"><h1>文档管理</h1>上传并索引文档，让问答有据可查。</div>')
    if "indexed" in state:
        st.success("已完成索引 · " + state.pop("indexed"))
    if "deleted" in state:
        st.toast("已从知识库移除 · " + state.pop("deleted"))
    with st.container(key="upload"):
        file = st.file_uploader("上传 TXT、Markdown 或文本型 PDF",
                                type=["txt", "md", "markdown", "pdf"],
                                key=f"file_{state.get('revision', 0)}")
        if file and st.button("处理并索引", icon=":material/arrow_upward:", type="primary"):
            try:
                with st.spinner("正在提取内容并建立索引…"):
                    httpx.post(f"{settings.api_base_url}/documents/upload",
                               files={"file": (file.name, file.getvalue(), file.type)},
                               timeout=120).raise_for_status()
                state.indexed = file.name
                state.revision = state.get("revision", 0) + 1
            except httpx.HTTPError as exc:
                state.upload_error = ("请检查文件是否包含可提取的文本。" if isinstance(exc, httpx.HTTPStatusError)
                                      and exc.response.status_code < 500 else "请检查 API 和 Ollama 服务后重试。")
            st.rerun()
        if "upload_error" in state:
            st.error("索引失败。" + state.pop("upload_error"))
    if items is None:
        return
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.subheader(f"我的文档 · {len(items)}", width="content", anchor=False)
        st.button("刷新", icon=":material/refresh:", type="tertiary")
    if not items:
        st.html('<div class="blank">还没有文档，上传后会显示在这里。</div>')
    for item in items:
        status, label = {"active": ("ok", "已索引"), "failed": ("bad", "索引失败"),
                         "delete_failed": ("bad", "删除失败")}.get(item["status"], ("wait", "处理中"))
        name = item["filename"]
        kind = Path(name).suffix[1:].upper()
        with st.container(key="doc_" + item["id"], horizontal=True, vertical_alignment="center"):
            st.html(f'<div class="row"><b>{escape(kind[:4])}</b><div>{escape(name)}'
                    f'<small>{item["chunk_count"]} 个片段 · {escape(item["created_at"][:10])}</small></div>'
                    f'<span class="{status}">{label}</span></div>')
            with st.popover("详情"):
                st.text(name)
                st.caption("文档 ID")
                st.code(item["id"], language=None)
            if st.button("删除", icon=":material/delete:", key="delete_" + item["id"],
                         disabled=item["status"] in ("processing", "deleting")):
                state.pending_delete = (item["id"], name)
    if "pending_delete" in state:
        confirm_delete(*state.pending_delete)


with st.container(key="workspace"):
    if page == "文档管理":
        library()
    else:
        chat()
