from typing import Any, Mapping, List
from dataclasses import dataclass

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

import ragoo
from ragoo import Retriever
from ragoo.rag.langchain.embeddings.ollama import EmbeddingsConfig, OllamaEmbeddingsConfig

@dataclass
class LangchainChromaConfig:
    documents: List[Document]
    collection_name: str
    embedding_config: EmbeddingsConfig
    backend: str

class LangchainChroma(Retriever):
    def __init__(self, config: LangchainChromaConfig):
        try:
            from langchain_community.vectorstores import Chroma
        except ImportError:
            raise ImportError(
                "Please install langchain_community to use this module."
            )
        self.set_init_params(
            config,
        )

    def _init_embedding(self, embedding_config: EmbeddingsConfig):
        if isinstance(embedding_config, OllamaEmbeddingsConfig):
            try:
                from langchain_ollama import OllamaEmbeddings
            except ImportError:
                raise ImportError(
                    "Please install langchain_ollama to use this module."
                )
            return OllamaEmbeddings(model=embedding_config.model)
        else:
            raise NotImplementedError(f"Unknown backend {embedding_config.backend}")

    @classmethod
    def from_documents(cls, config: LangchainChromaConfig) -> "LangchainChroma":
        new_obj = cls(config)
        new_obj.embedding = new_obj._init_embedding(config.embedding_config)
        backend = config.backend
        if backend == "documents":
            vectorstore = Chroma.from_documents(documents=config.documents, collection_name=config.collection_name, embedding=new_obj.embedding)
            new_obj.retriever = vectorstore.as_retriever()
            return new_obj
        else:
            raise NotImplementedError(f"Unknown backend {backend}")
        

    @ragoo.make
    def invoke(self, *args: Any, **kwargs: Mapping[str, Any]):
        retrieved_docs = self.retriever.invoke(*args, **kwargs)
        return retrieved_docs