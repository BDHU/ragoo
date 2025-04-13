import sys
import os
from typing import Any, List, Mapping
from . import prompts


sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever, Augmenter
from ragoo.rag.langchain.llms.chat_models import LangchainChatOpenAI
from ragoo.utils import ResponseMetadata
from collections import defaultdict
from vllm import RequestOutput


class IRCoTRetriever(ChromaRetriever):
    def __init__(self, k: int, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
        self.k = k

    @ragoo.make
    def query(
        self, query_texts, *args: Any, **kwargs: Mapping[str, Any]
    ) -> List[List[str]]:
        return (
            super()
            .query(
                query_texts=query_texts,
                n_results=self.k,
                include=["documents"],
                *args,
                **kwargs,
            )
            .get()["documents"]
        )


class IRCoTAugmenter(Augmenter):
    def __init__(self, *args, **kwargs) -> None:
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }
        self.args = args
        self.kwargs = kwargs
        super().__init__(*args, **kwargs)

        self.documents = defaultdict(list)
        self.thoughts = defaultdict(list)
        self.max_num_paras = 15

    @ragoo.make
    def add_thought(
        self, responses, request_ids, *args: Any, **kwargs: Mapping[str, Any]
    ) -> List[List[str]]:
        results = []
        for response, req_id in zip(responses, request_ids):
            if isinstance(response, RequestOutput):
                response = response.outputs[0].text
            self.thoughts[req_id].append(response)
            results.append(response)

        return [results]

    @ragoo.make
    def generate_prompt(
        self, documents, queries, request_ids, *args: Any, **kwargs: Mapping[str, Any]
    ) -> List[str]:
        results = []
        for docs, query, req_id in zip(documents, queries, request_ids):
            seen = set(self.documents[req_id])
            combined_documents = [doc for doc in docs if doc not in seen]
            seen.update(combined_documents)

            self.documents[req_id] = (self.documents[req_id] + combined_documents)[
                -self.max_num_paras :
            ]

            passages = "\n".join(self.documents[req_id])
            thoughts = " ".join(self.thoughts[req_id])

            prompt = f"{prompts.system_instruction}\n\nPassages: {passages}\n\nQuestion: {query}\n\nThoughts: {thoughts}"
            results.append(prompt)

        return [results]

class GenChatOpenAI(LangchainChatOpenAI):
    def __init__(self, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
    
    @ragoo.make
    def generate(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any]
    ) -> Mapping[str, str]:
        queries = states
        
        results = self.llm.batch(queries, *args, **kwargs)
        results = [(r.content, ResponseMetadata(prompt_tokens=r.usage_metadata.get('input_tokens'), completion_tokens=r.usage_metadata.get('output_tokens')).__dict__) for r in results]
        return results
    
    @ragoo.make
    def batch(self, prompts, *args, **kwargs):
        try:
            results = self.llm.batch(prompts)
        except Exception as e:
            results = prompts
        results = [r.content for r in results]
        return [results]

class IRCoT:
    def __init__(self, k: int = 6, path: str = "./chroma_db"):
        self.retriever = IRCoTRetriever(k, path=path)
        self.augmenter = IRCoTAugmenter()
        self.generator = GenChatOpenAI(
            openai_api_key="EMPTY",
            openai_host="localhost",
            openai_port=8000,
            max_tokens=512,
            temperature=0,
            model="meta-llama/Llama-3.1-8B-Instruct"
        )
        """
        docker run --rm --gpus device=0 \
        -p 8000:8000 \
        vllm/vllm-openai:latest \
        --model meta-llama/Meta-Llama-3.1-8B-Instruct
        """

    def add_docs(self, documents):
        self.retriever.add(
            documents=documents, ids=[str(i) for i in range(len(documents))]
        )

    def __call__(
        self,
        query: str,
        request_id: int = 0,
        steps: int = 8,
        verbose: bool = False,
    ):
        if verbose:
            print(f"Query: {query}")
        current_thought = query

        for step in range(steps):
            if verbose:
                print(f"Step {step + 1}/{steps}")

            relevant_docs = self.retriever.query([current_thought]).get()

            prompt = self.augmenter.generate_prompt(
                relevant_docs, [query], [request_id]
            ).get()

            if verbose:
                print(f"Prompt: {prompt}")

            response = self.generator.generate(prompt)

            current_thought = self.augmenter.add_thought(response, [request_id])
            if verbose:
                print(f"Response: {current_thought}")

            # If the answer is found, break the loop
            if isinstance(current_thought, str) and "answer is:" in current_thought:
                break

        return current_thought

    def ragoo_call(
        self,
        query: str,
        request_id: int,
        steps: int = 8,
    ):
        current_thought = query

        for _ in range(steps):
            relevant_docs = self.retriever.query(current_thought)
            prompt = self.augmenter.generate_prompt(relevant_docs, query, request_id)
            response = self.generator.generate(prompt)
            current_thought = self.augmenter.add_thought(response, request_id)

        return current_thought
