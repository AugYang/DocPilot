from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.embeddings import Embeddings

from .config_data import Settings
from .ollama_embeddings import OllamaEmbeddings


def create_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "ollama":
        return OllamaEmbeddings(settings.embedding_model_name)
    if settings.embedding_provider == "dashscope":
        return DashScopeEmbeddings(model=settings.embedding_model_name)
    raise ValueError("EMBEDDING_PROVIDER must be ollama or dashscope")
