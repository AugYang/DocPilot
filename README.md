# DocPilot · 中文文档问答

把 TXT、Markdown 或文本型 PDF 放进知识库，用中文提问，展开参考片段核对原文。DocPilot 也提供独立的检索接口，可以在接入聊天模型之前，先验证文档能否被正确找到。

**Python 3.12 · FastAPI · Streamlit · LangChain · Chroma · Ollama**

![DocPilot 知识问答首页](docs/docpilot.png)

## 从第一份文档开始

准备好 Python 3.12、[uv](https://docs.astral.sh/uv/) 和 [Ollama](https://ollama.com/download)。以下命令适用于 Linux、WSL 或 macOS。

```bash
git clone https://github.com/AugYang/DocPilot.git
cd DocPilot
uv sync --locked
cp .env.example .env
ollama pull qwen3-embedding:0.6b
```

保持 Ollama 服务运行。如果无法连接，在单独的终端运行 `ollama serve`。

**仅体验文档索引与检索时，可以留空 API Key。** 要生成回答，请在本地 `.env` 中填写 `DASHSCOPE_API_KEY`，并把 `CHAT_MODEL_NAME` 设为账号已开通的聊天模型。聊天调用可能产生费用。

在项目根目录打开两个终端。第一个启动 API。

```bash
uv run uvicorn rag.api.main:app --host 127.0.0.1 --port 8000
```

第二个启动界面。

```bash
uv run streamlit run src/rag/app_api.py --server.address 127.0.0.1 --server.port 8501
```

打开 [DocPilot](http://localhost:8501)，在「文档管理」中选择 [Aurora X1 示例文档](evaluation/corpus/enterprise_v2/01_aurora_x1.txt)，点击「处理并索引」。看到「已索引」后，回到「知识问答」试问 **Aurora X1 支持多少瓦的有线快充？**

没有配置聊天模型时，可以直接运行下面的请求。检查返回的 `items` 是否包含示例中的 45W 快充条款。

```bash
curl -s http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"query":"Aurora X1 有线快充功率","mode":"hybrid_rerank","candidate_k":10,"top_k":3}'
```

## 工作原理

```mermaid
flowchart LR
    UI[Streamlit] --> API[FastAPI]
    API --> Ingest[解析与分块]
    Ingest --> Embed[Ollama 本地向量化]
    Embed --> Index[(Chroma)]
    API --> Search[检索与参考片段]
    Index --> Search
    API --> Chat[多轮问答]
    Index --> Chat
    Chat --> Model[云端聊天模型]
    API --> DB[(SQLite)]
```

- **文档管理** 支持按内容去重、查看索引状态、确认删除并重新上传。扫描件需要先做 OCR。
- **多轮对话** 点击「新对话」立即保存独立会话。历史下拉框可切换会话并恢复消息与参考片段。
- **检索实验** 支持向量检索、BM25、基于 RRF 的混合检索，以及按词项重合度重排。可选模式为 `dense`、`bm25`、`hybrid`、`dense_rerank` 和 `hybrid_rerank`。
- **引用边界** 当前聊天链单独执行向量检索，界面展示的参考片段由混合检索与重排生成。两组片段可能不同，重要信息请核对原文。

## 配置与数据

完整变量见 [配置模板](.env.example)。模板启用本机 Ollama，聊天通过 OpenAI 兼容接口连接 DashScope。

| 变量 | 用途 |
| --- | --- |
| `EMBEDDING_PROVIDER`、`EMBEDDING_MODEL_NAME` | 默认使用 Ollama 和 `qwen3-embedding:0.6b`，也支持 DashScope |
| `OLLAMA_BASE_URL` | 本地 Ollama 地址，默认 `http://127.0.0.1:11434` |
| `DASHSCOPE_API_KEY`、`DASHSCOPE_BASE_URL`、`CHAT_MODEL_NAME` | 云端凭据、服务地址和聊天模型 |
| `CHROMA_COLLECTION_NAME`、`MD5_RECORD_PATH`、`SQLITE_PATH` | 向量集合、去重记录和文档与会话数据库 |

切换向量模型时，为以上三个存储设置使用新名称，并重新索引文档。原有会话仍保存在原数据库中。

> 本项目面向单用户本地使用，未提供登录和用户隔离。不要将服务直接暴露到公网。生成回答时，问题、相关文档片段及对话上下文会发送给配置的聊天服务。删除文档后，历史对话中已保存的引用仍会保留。

## API 与部署

启动后可在 [Swagger UI](http://localhost:8000/docs) 查看请求参数和响应结构。

| 接口 | 功能 |
| --- | --- |
| `GET /health` | 检查服务状态 |
| `POST /documents/upload`、`GET /documents`、`DELETE /documents/{id}` | 上传、列出和删除文档 |
| `POST /retrieve`、`POST /chat` | 检索片段、生成回答 |
| `POST /sessions`、`GET /sessions`、`GET /sessions/{id}/messages` | 创建会话、列出会话和读取历史 |

也可使用 `docker compose up --build` 启动前后端。Compose 将数据保存在独立卷中。容器默认通过 `http://host.docker.internal:11434` 连接宿主机 Ollama。如果宿主机仅监听回环地址，请改用上面的本地启动方式，或将 `OLLAMA_DOCKER_URL` 指向容器可访问的可信服务。

## 测试与检索评估

```bash
uv run pytest -q
uv run python -m rag.evaluation.dataset_validator \
  --dataset evaluation/datasets/enterprise_v2.json --json
```

仓库附带 [合成评测集](evaluation/datasets/enterprise_v2.json)，包括 30 份模拟业务文档和 60 个问题。评测材料不会自动导入个人知识库。下面的命令只预览索引计划。

```bash
uv run python -m rag.evaluation.index_corpus \
  --dataset evaluation/datasets/enterprise_v2.json \
  --collection-name rag_enterprise_benchmark
```

确认计划后可追加 `--execute` 建立独立评测索引。更多说明见 [检索原理](docs/retrieval_explained.md) 和 [语料说明](evaluation/corpus/README.md)。
