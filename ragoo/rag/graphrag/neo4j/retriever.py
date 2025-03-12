from typing import Optional, Any, Callable
from pydantic import ValidationError
import logging
from dataclasses import dataclass

import ragoo
from ragoo import Retriever
from ragoo.rag.graphrag.neo4j.embedder import (
    Neo4jEmbedderConfig,
    init_neo4j_embedder,
)
from ragoo.rag.graphrag.neo4j.driver import Neo4jDriverConfig, init_neo4j_driver

import neo4j
from neo4j_graphrag.types import (
    VectorSearchModel,
    SearchType,
    RawSearchResult,
    RetrieverResult,
    RetrieverResultItem,
)
from neo4j_graphrag.exceptions import (
    EmbeddingRequiredError,
    SearchValidationError,
)
from neo4j_graphrag.neo4j_queries import get_search_query


logger = logging.getLogger(__name__)


@dataclass
class Neo4jRetrieverConfig:
    backend: str
    index_name: str
    driver_config: Neo4jDriverConfig
    embedder_config: Neo4jEmbedderConfig
    return_properties: Optional[list[str]] = None
    neo4j_database: Optional[str] = None


class Neo4jVectorRetriever(Retriever):
    def __init__(
        self,
        config: Neo4jRetrieverConfig,
    ) -> None:
        self.set_init_params(config)
        self.backend = config.backend
        self.index_name = config.index_name
        self.driver = init_neo4j_driver(config.driver_config)
        self.embedder = init_neo4j_embedder(config.embedder_config)
        self.return_properties = config.return_properties
        self.neo4j_database = config.neo4j_database

    def get_result_formatter(self) -> Callable[[neo4j.Record], RetrieverResultItem]:
        """
        Returns the function to use to transform a neo4j.Record to a RetrieverResultItem.
        """
        if hasattr(self, "result_formatter"):
            return self.result_formatter or self.default_record_formatter
        return self.default_record_formatter

    def default_record_formatter(self, record: neo4j.Record) -> RetrieverResultItem:
        """
        Best effort to guess the node-to-text method. Inherited classes
        can override this method to implement custom text formatting.
        """
        return RetrieverResultItem(content=str(record), metadata=record.get("metadata"))


    @ragoo.make
    def search(self, *args: Any, **kwargs: Any) -> RetrieverResult:
        """Search method. Call the `get_search_results` method that returns
        a list of `neo4j.Record`, and format them using the function returned by
        `get_result_formatter` to return `RetrieverResult`.
        """
        raw_result = self.get_search_results(*args, **kwargs)
        formatter = self.get_result_formatter()
        search_items = [formatter(record) for record in raw_result.records]
        metadata = raw_result.metadata or {}
        metadata["__retriever"] = self.__class__.__name__
        return RetrieverResult(
            items=search_items,
            metadata=metadata,
        )

    def get_search_results(
        self,
        query_vector: Optional[list[float]] = None,
        query_text: Optional[str] = None,
        top_k: int = 5,
        effective_search_ratio: int = 1,
        filters: Optional[dict[str, Any]] = None,
    ) -> RawSearchResult:
        try:
            validated_data = VectorSearchModel(
                query_vector=query_vector,
                query_text=query_text,
                top_k=top_k,
                effective_search_ratio=effective_search_ratio,
                filters=filters,
            )
        except ValidationError as e:
            raise SearchValidationError(e.errors()) from e
        
        parameters = validated_data.model_dump(exclude_none=True)
        parameters["vector_index_name"] = self.index_name
        if filters:
            del parameters["filters"]

        if query_text:
            if not self.embedder:
                raise EmbeddingRequiredError(
                    "Embedding method required for text query."
                )
            query_vector = self.embedder.embed(query_text).reshape(-1)
            parameters["query_vector"] = query_vector
            del parameters["query_text"]

        search_query, search_params = get_search_query(
            search_type=SearchType.VECTOR,
            return_properties=self.return_properties,
            filters=filters,
        )

        parameters.update(search_params)

        logger.debug("VectorRetriever Cypher parameters: %s", parameters)
        logger.debug("VectorRetriever Cypher query: %s", search_query)

        records, _, _ = self.driver.execute_query(
            search_query,
            parameters,
            database_=self.neo4j_database,
            routing_=neo4j.RoutingControl.READ,
        )

        return RawSearchResult(records=records)

    @ragoo.make
    def batched_search(
        self,
        query_vectors: Optional[list[list[float]]] = None,
        query_texts: Optional[list[str]] = None,
        top_k: int = 5,
        effective_search_ratio: int = 1,
        filters: Optional[dict[str, Any]] = None,
    ):
        pass

def init_retriever(
    retriever_config: Neo4jRetrieverConfig,
) -> Retriever:
    backend = retriever_config.backend
    if backend == "vector":
        return Neo4jVectorRetriever(config=retriever_config)
    else:
        raise NotImplementedError(f"Backend {backend} not implemented.")