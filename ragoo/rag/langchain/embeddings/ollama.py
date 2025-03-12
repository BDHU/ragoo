from dataclasses import dataclass

from ragoo.rag.langchain.embeddings.embedding import EmbeddingsConfig

@dataclass
class OllamaEmbeddingsConfig(EmbeddingsConfig):
    model: str
    backend: str = "ollama"