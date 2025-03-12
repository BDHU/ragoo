from dataclasses import dataclass

@dataclass
class EmbeddingsConfig:
    model: str
    backend: str