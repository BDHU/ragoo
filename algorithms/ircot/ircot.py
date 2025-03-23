import sys
import os
import chromadb.utils.embedding_functions as embedding_functions

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever, Augmenter, GoogleGenerator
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

    @ragoo.make
    def add_thought(self, response, request_id):
        self.thoughts[request_id].append(response)
        return response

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

        newline = "\n"
        return f"Passages: {newline.join(self.documents[request_id])}\n\nQuestion: {query}\n\nThoughts: {' '.join(self.thoughts[request_id])}"


class IRCoT:
    def __init__(self):
        self.retriever = ChromaRetriever()
        self.augmenter = IRCoTAugmenter()
        self.generator = GoogleGenerator(
            API_KEY=os.environ["GOOGLE_KEY"],
            system_instruction=prompts.ircot_reason_instruction
            + "\n\n"
            + prompts.few_shot_examples,
        )
        self.generator.generate = self.generate.__get__(self.generator)

    @ragoo.make
    def generate(self, prompt: str):
        model = self.model
        response = model.generate_content(prompt).text.split(".")[0]
        return response

    def add_docs(self, documents):
        self.retriever.add(
            documents=documents, ids=[str(i) for i in range(len(documents))]
        )

    def __call__(self, query: str, request_id: int, k: int = 4, steps: int = 8):
        print(f"Query: {query}")
        current_thought = query

        for step in range(steps):
            print(f"Step {step + 1}/{steps}")

            relevant_docs = self.retriever.query(
                query_texts=current_thought, n_results=k, include=["documents"]
            )

            prompt = self.augmenter.generate_prompt(relevant_docs, query, request_id)
            print(f"Prompt: {prompt}")
            generated_response = self.generator.generate(prompt)
            current_thought = self.augmenter.add_thought(generated_response, request_id)
            print(f"Response: {current_thought}")

            # If the answer is found, break the loop
            if "So the answer is:" in current_thought.get():
                break
            # Otherwise, use the updated thought to refine the query further

        return current_thought
