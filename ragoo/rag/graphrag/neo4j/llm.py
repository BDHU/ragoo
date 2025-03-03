from typing import Any, Mapping
from dataclasses import dataclass

@dataclass
class Neo4jLLMConfig:
    backend: str
    arguments: Mapping[str, Any]

def init_llm(config: Neo4jLLMConfig):
    if config.backend == "vllm":
        from ragoo.rag.llm.vllm import VLLM
        return VLLM(**config.arguments)
    else:
        raise NotImplementedError(f"Unknown LLM backend: {config.backend}")