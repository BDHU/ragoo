from dataclasses import dataclass

@dataclass
class OllamaEmbeddingsConfig:
    embedding_model: str
    backend: str = "ollama"