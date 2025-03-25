import sys
import os

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever, Augmenter, VLLM
from . import prompts
from collections import defaultdict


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
        self.tokens_generated = 0

    @ragoo.make
    def add_thought(self, response, request_id):
        response = response[0].outputs[0]
        self.tokens_generated += len(response.token_ids)
        text = response.text
        self.thoughts[request_id].append(text)
        return text

    @ragoo.make
    def generate_prompt(self, documents, query, request_id):
        def flatten_list(l):
            flattened = []
            for item in l:
                if isinstance(item, list):
                    flattened.extend(item)
                else:
                    flattened.append(item)
            return flattened

        new_documents = flatten_list(documents["documents"])

        seen = set(self.documents[request_id])
        combined_documents = []
        for doc in new_documents:
            if doc not in seen:
                seen.add(doc)
                combined_documents.append(doc)

        self.documents[request_id] = combined_documents[-self.max_num_paras :]
        return f"{prompts.system_instruction}\n\nPassages: {"\n".join(self.documents[request_id])}\n\nQuestion: {query}\n\nThoughts: {' '.join(self.thoughts[request_id])}"


class IRCoT:
    def __init__(self):
        self.retriever = ChromaRetriever()
        self.augmenter = IRCoTAugmenter()
        self.generator = VLLM(model="meta-llama/Meta-Llama-3-8B-Instruct") 

    def get_tokens_generated(self):
        return self.augmenter.tokens_generated

    def add_docs(self, documents):
        self.retriever.add(
            documents=documents, ids=[str(i) for i in range(len(documents))]
        )

    def __call__(
        self,
        query: str,
        request_id: int,
        k: int = 4,
        steps: int = 8,
        verbose: bool = False,
    ):
        if verbose:
            print(f"Query: {query}")
        current_thought = query

        for step in range(steps):
            if verbose:
                print(f"Step {step + 1}/{steps}")

            relevant_docs = self.retriever.query(
                query_texts=current_thought, n_results=k, include=["documents"]
            )

            prompt = self.augmenter.generate_prompt(relevant_docs, query, request_id)
            if verbose:
                print(f"Prompt: {prompt}")
            response = self.generator.generate(prompt)
            current_thought = self.augmenter.add_thought(response, request_id)
            if verbose:
                print(f"Response: {current_thought}")

            # If the answer is found, break the loop
            if "answer is:" in current_thought.get():
                break

        return current_thought
