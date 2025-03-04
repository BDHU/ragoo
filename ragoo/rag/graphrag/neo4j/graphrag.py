from typing import Optional, Dict, Any, Union, List, Iterable, Sequence, cast
from dataclasses import dataclass
import warnings
import logging

from pydantic import ValidationError

import ragoo
from ragoo.rag.augment import Augmenter
from ragoo.rag.graphrag.neo4j.llm import Neo4jLLMConfig, init_llm

from neo4j_graphrag.generation.prompts import RagTemplate
from neo4j_graphrag.generation.types import RagSearchModel
from neo4j_graphrag.llm.types import BaseMessage, SystemMessage, UserMessage, MessageList
from neo4j_graphrag.exceptions import (
    SearchValidationError,
)
from neo4j_graphrag.types import LLMMessage, RetrieverResult
from neo4j_graphrag.message_history import MessageHistory
from neo4j_graphrag.exceptions import LLMGenerationError

from ragoo.rag.graphrag.neo4j.retriever import Neo4jVectorRetriever, Neo4jRetrieverConfig, init_retriever

from vllm.sampling_params import SamplingParams

logger = logging.getLogger(__name__)

class PromptAugmenter(Augmenter):
    @ragoo.make
    def format(
        self,
        retriever_result: RetrieverResult,
        query_text: str,
        examples: Optional[str] = None,
        prompt_template: RagTemplate = RagTemplate(),
    ) -> str:
        context = "\n".join(item.content for item in retriever_result.items)
        prompt = prompt_template.format(
            query_text=query_text, context=context, examples=examples
        )
        logger.debug(f"RAG: retriever_result={retriever_result}")
        logger.debug(f"RAG: prompt={prompt}")
        return prompt
    
    @ragoo.make
    def get_messages(
        self,
        input: str,
        message_history: Optional[List[BaseMessage]] = None,
        system_instruction: Optional[str] = None,
    ) -> Sequence[BaseMessage]:
        messages = []
        if system_instruction:
            messages.append(SystemMessage(content=system_instruction).model_dump())
        if message_history:
            if isinstance(message_history, MessageHistory):
                message_history = message_history.messages
            try:
                MessageList(messages=cast(list[BaseMessage], message_history))
            except ValidationError as e:
                raise LLMGenerationError(e.errors()) from e
            messages.extend(cast(Iterable[dict[str, Any]], message_history))
        messages.append(UserMessage(content=input).model_dump())
        return messages  # type: ignore


class GraphRAG:
    def __init__(
        self,
        retriever_config: Neo4jRetrieverConfig,
        llm_config: Neo4jLLMConfig,
        prompt_template: RagTemplate = RagTemplate(),
    ):
        self.retriever = init_retriever(retriever_config)
        self.llm = init_llm(llm_config)
        self.driver = self.retriever.driver
        self.augmenter = PromptAugmenter()
        self.prompt_template = prompt_template

    @ragoo.make
    def build_query(
        self,
        query_text: str,
        message_history: Optional[List[LLMMessage]] = None,
    ) -> str:
        summary_system_message = "You are a summarization assistant. Summarize the given text in no more than 300 words."
        if message_history:
            raise NotImplementedError("Message history is not yet supported.")
        return query_text
    
    def search(
        self,
        query_text: str = "",
        message_history: Optional[Union[List[LLMMessage], MessageHistory]] = None,
        examples: str = "",
        retrieve_config: Optional[Dict[str, Any]] = None,
        return_context: bool | None = None,
        sampling_params: Optional[Union[SamplingParams,
                                    list[SamplingParams]]] = None,
    ):
        if return_context is None:
            warnings.warn(
                "The default value of 'return_context' will change from 'False' to 'True' in a future version.",
                DeprecationWarning,
            )
            return_context = True
        try:
            validated_data = RagSearchModel(
                query_text=query_text,
                examples=examples,
                retriever_config=retrieve_config or {},
                return_context=return_context,
            )
        except ValidationError as e:
            raise SearchValidationError(e.errors())
        if isinstance(message_history, MessageHistory):
            message_history = message_history.messages
        query = self.build_query(validated_data.query_text, message_history)
        retriever_result: RetrieverResult = self.retriever.search(
            query_text=query, **validated_data.retriever_config
        )
        prompt = self.augmenter.format(
            retriever_result=retriever_result,
            query_text=query_text,
            examples=validated_data.examples,
            prompt_template=self.prompt_template,
        )

        messages = self.augmenter.get_messages(
            input=prompt,
            message_history=message_history,
            system_instruction=self.prompt_template.system_instructions,
        )

        answer = self.llm.chat(messages, sampling_params=sampling_params, use_tqdm=False)

        return answer