from dataclasses import dataclass
from typing import Any, Mapping

import ragoo
from ragoo import Retriever

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

@dataclass
class LangchainInMemoryVectorStoreConfig:
    embedding_model: str
    backend: str

class LangchainInMemoryVectorStore(Retriever):
    def __init__(self, config: LangchainInMemoryVectorStoreConfig):
        backend = config.backend
        if backend == "ollama":
            self.embedding = OllamaEmbeddings(model=config.embedding_model)
        else:
            raise NotImplementedError(f"Unknown backend {backend}")
        
        self.vector_store = InMemoryVectorStore(self.embedding)
    
    def add_documents(self, *args: Any, **kwargs: Mapping[str, Any]):
        return self.vector_store.add_documents(*args, **kwargs)
    
    @ragoo.make
    def similarity_search(self, *args: Any, **kwargs: Mapping[str, Any]):
        retrieved_docs = self.vector_store.similarity_search(*args, **kwargs)
        return {"context": retrieved_docs}