import sys, os
from typing import Any, Optional
from pydantic import ValidationError
import logging, random

import numpy as np

sys.path.append(os.environ['WORKSPACE_DIR'])

import neo4j
from neo4j_graphrag.types import (
    VectorSearchModel,
    SearchType,
    RawSearchResult,
)
from neo4j_graphrag.exceptions import (
    EmbeddingRequiredError,
    SearchValidationError,
)
from neo4j_graphrag.neo4j_queries import get_search_query

import ragoo
from ragoo.rag.graphrag.neo4j.graphrag import GraphRAG
from ragoo.rag.graphrag.neo4j.driver import Neo4jDriverConfig
from ragoo.rag.graphrag.neo4j.embedder import Neo4jEmbedderConfig
from ragoo.rag.graphrag.neo4j.retriever import Neo4jRetrieverConfig, Neo4jVectorRetriever
from ragoo.rag.graphrag.neo4j.llm import Neo4jLLMConfig

logger = logging.getLogger(__name__)

"""
This is a bogus search method which will replace the original
search method from Neo4jVectorRetriever. This is because
we are using a demo database created by Neo4j which uses
OpenAI embedding models, instead of open-source models.
As a result, after we fetch an embedding, we create a bogus
embedding so that we can still use the demo database for now.
"""

def bogus_get_search_results(
    self,
    query_vector: Optional[list[float]] = None,
    query_text: Optional[str] = None,
    top_k: int = 5,
    effective_search_ratio: int = 1,
    filters: Optional[dict[str, Any]] = None,
):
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

        # ---------------------------------------------------------
        query_vector = np.random.rand(1536)
        # ---------------------------------------------------------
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
Neo4jVectorRetriever.get_search_results = bogus_get_search_results


url = "neo4j+s://demo.neo4jlabs.com"
auth = ("recommendations", "recommendations")
driver_conf = Neo4jDriverConfig(url=url, auth=auth)

embedder_conf = Neo4jEmbedderConfig(
    model_id="mixedbread-ai/mxbai-embed-large-v1",
    backend="hf",
)

retriever_conf = Neo4jRetrieverConfig(
    backend="vector",
    index_name="moviePlotsEmbedding",
    driver_config=driver_conf,
    embedder_config=embedder_conf,
    return_properties=["title", "plot"],
)

llm_config = Neo4jLLMConfig(
    backend='vllm',
    arguments={
        "model": "meta-llama/Llama-3.2-1B-Instruct",
        "enforce_eager": True,
    },
)

rag = GraphRAG(
    retriever_config=retriever_conf,
    llm_config=llm_config,
)

query_text = "What movies are sad romances?"
response = rag.search(query_text=query_text)
print(response)
