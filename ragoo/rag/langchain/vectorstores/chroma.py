from typing import Any, Mapping, List, Union
from dataclasses import dataclass
import concurrent.futures

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

import ragoo
from ragoo import Retriever
from ragoo.rag.langchain.embeddings.ollama import EmbeddingsConfig, OllamaEmbeddingsConfig
from ragoo.utils import batch_to_dict, dict_to_batch

def convert_docs_to_wrapper(docs: List[List[Document]]) -> List[List[Mapping[str, Any]]]:
    """
    Convert a list of Langchain Document objects to a list of DocumentWrapper TypedDicts.
    This is used to ensure compatibility with pickle serialization.
    """
    if not docs:
        return []
    
    if isinstance(docs[0], Document):
        # Already in the correct format, return as is
        return [[{'content': doc.page_content, 'metadata': doc.metadata} for doc in docs]]
    elif isinstance(docs[0], list):
        # Handle the case where docs is a list of lists (e.g., from a loader)
        result = []
        for doc_list in docs:
            if not isinstance(doc_list, list):
                raise ValueError("Expected a list of lists for documents")
            wrapper_list = []
            for doc in doc_list:
                if not isinstance(doc, Document):
                    raise ValueError("Expected Document type")
                wrapper_list.append({'content': doc.page_content, 'metadata': doc.metadata})
            result.append(wrapper_list)
        
        return result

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
        self.embedding = self._init_embedding(config.embedding_config)
        
        if config.backend == "documents":
            vectorstore = Chroma.from_documents(documents=config.documents, collection_name=config.collection_name, embedding=self.embedding)
            self.retriever = vectorstore.as_retriever()
        else:
            raise NotImplementedError(f"Unknown backend {config.backend}")
        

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

    # @classmethod
    # def from_documents(cls, config: LangchainChromaConfig) -> "LangchainChroma":
    #     new_obj = cls(config)
    #     new_obj.embedding = new_obj._init_embedding(config.embedding_config)
    #     backend = config.backend
    #     if backend == "documents":
    #         vectorstore = Chroma.from_documents(documents=config.documents, collection_name=config.collection_name, embedding=new_obj.embedding)
    #         new_obj.retriever = vectorstore.as_retriever()
    #         return new_obj
    #     else:
    #         raise NotImplementedError(f"Unknown backend {backend}")
        

    @ragoo.make
    def invoke(
        self,
        states: List[Any],
        *args: Any,
        **kwargs: Mapping[str, Any],
    ) -> List[List[Document]]:
        queries = states
        
        if isinstance(queries, str):
            retrieved_results = [self.retriever.invoke(queries, *args, **kwargs)]
            retrieved_results_wrapper = convert_docs_to_wrapper(retrieved_results)
            # For a single query, just invoke directly
            results = {'queries' : queries, 'docs' : retrieved_results_wrapper}
            return dict_to_batch(results)  # Ensure the results are in batch format for consistency
        else:
            # For multiple queries, use a ThreadPoolExecutor to process in parallel
            with concurrent.futures.ThreadPoolExecutor() as executor:
                # Create a function that will invoke the retriever with a specific query
                def invoke_with_query(query):
                    return self.retriever.invoke(query, *args, **kwargs)
                
                # Map the function to each query and collect the results
                results = list(executor.map(invoke_with_query, queries))
                results_wrapper = convert_docs_to_wrapper(results)
                results = {'queries' : queries, 'docs' : results_wrapper}
                return dict_to_batch(results)  # Ensure the results are in batch format for consistency