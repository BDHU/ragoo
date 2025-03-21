import sys
import os
import chromadb.utils.embedding_functions as embedding_functions

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever, Augmenter, GoogleGenerator
from . import prompts


class IRCoTAugmenter(Augmenter):
    def __init__(self, *args, **kwargs) -> None:
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }
        self.args = args
        self.kwargs = kwargs
        super().__init__(*args, **kwargs)

        self.documents = []
        self.thoughts = []

    @ragoo.make
    def add_thought(self, response):
        self.thoughts.append(response)
        return response

    @ragoo.make
    def generate_prompt(self, documents, query):
        def flatten_list(l):
            flattened = []
            for item in l:
                # Only flatten if item is a list; treat strings as atomic.
                if isinstance(item, list):
                    flattened.extend(item)
                else:
                    flattened.append(item)
            return flattened

        self.documents = list(set(self.documents + flatten_list(documents)))
        return f"Passages:{documents}\nQuestion: {query}\nThought: {' '.join(self.thoughts)}"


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

    def __call__(self, query: str, k: int=3, steps: int=8):
        current_thought = query
        for _ in range(steps):
            relevant_docs = self.retriever.query(
                query_texts=current_thought, n_results=k
            )
            prompt = self.augmenter.generate_prompt(relevant_docs, query)
            generated_response = self.generator.generate(prompt)
            current_thought = self.augmenter.add_thought(generated_response)

            # If the answer is found, break the loop
            if "So the answer is:" in current_thought.get():
                break
            # Otherwise, use the updated thought to refine the query further

        return current_thought
