import sys
import os
from typing import Any

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever, Augmenter, VLLM
from . import prompts
from collections import defaultdict
from vllm import RequestOutput


class IRCoTRetriever(ChromaRetriever):
    def __init__(self, k: int, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
        self.k = k

    @ragoo.make
    def query(self, query_texts):
        return (
            super()
            .query(
                query_texts=query_texts,
                n_results=self.k,
                include=["documents"],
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
    def add_thought(self, batch):
        results = []
        for entry in batch:
            response = entry.get("args", [])[0]
            request_id = entry.get("args", [])[1]
            if isinstance(response, RequestOutput):
                response = response.outputs[0].text
            self.thoughts[request_id].append(response)
            results.append(response)
        return results

    @ragoo.make
    def generate_prompt(self, batch):
        results = []
        for entry in batch:
            documents = entry.get("args", [])[0]
            query = entry.get("args", [])[1]
            request_id = entry.get("args", [])[2]

            seen = set(self.documents[request_id])
            combined_documents = [doc for doc in documents if doc not in seen]
            seen.update(combined_documents)

            self.documents[request_id] = (
                self.documents[request_id] + combined_documents
            )[-self.max_num_paras :]

            passages = "\n".join(self.documents[request_id])
            thoughts = " ".join(self.thoughts[request_id])

            prompt = f"{prompts.system_instruction}\n\nPassages: {passages}\n\nQuestion: {query}\n\nThoughts: {thoughts}"
            results.append(prompt)
        return results


class IRCoT:
    def __init__(self, k: int = 6, path: str = "./chroma_db"):
        self.retriever = IRCoTRetriever(k, path=path)
        self.augmenter = IRCoTAugmenter()
        self.generator = VLLM(model="meta-llama/Meta-Llama-3.1-8B-Instruct")
        self.request_id = 0

    def add_docs(self, documents):
        self.retriever.add(
            documents=documents, ids=[str(i) for i in range(len(documents))]
        )

    def __call__(
        self,
        query: str,
        request_id: int = None,
        steps: int = 8,
        verbose: bool = False,
    ):
        request_id = self.request_id
        self.request_id += 1

        if verbose:
            print(f"Query: {query}")
        current_thought = query

        for step in range(steps):
            if verbose:
                print(f"Step {step + 1}/{steps}")
            
            relevant_docs = self.retriever.query(query_texts=current_thought)
            prompt = self.augmenter.generate_prompt(
                [{"args": [relevant_docs.get()[0], query, request_id]}]
            )
            if verbose:
                print(f"Prompt: {prompt}")

            response = self.generator.generate(prompt)
            current_thought = self.augmenter.add_thought(
                [{"args": [response.get()[0], request_id]}]
            ).get()[0]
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
        steps: int = 10,
    ):
        current_thought = query

        for _ in range(steps):
            relevant_docs = self.retriever.query(query_texts=current_thought)
            prompt = self.augmenter.generate_prompt(relevant_docs, query, request_id)
            response = self.generator.generate(prompt)
            current_thought = self.augmenter.add_thought(response, request_id)

        return current_thought
