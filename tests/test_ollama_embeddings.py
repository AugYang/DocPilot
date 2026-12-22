from rag.config_data import Settings
from rag.embeddings import create_embeddings
from unittest.mock import patch

import httpx


def test_local_embedding_batches(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/")
    model = "qwen3-embedding:0.6b"
    encoder = create_embeddings(Settings(embedding_provider="ollama", embedding_model_name=model))
    batches = []

    def respond(client, url, json):
        assert url == "http://localhost:11434/api/embed"
        assert json["model"] == model
        batches.append(len(json["input"]))
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"embeddings": [[float(x)] for x in json["input"]]})

    with patch.object(httpx.Client, "post", respond):
        assert encoder.embed_documents([str(i) for i in range(17)]) == [[i] for i in range(17)]
        assert encoder.embed_query("42") == [42]
        assert batches == [16, 1, 1]
