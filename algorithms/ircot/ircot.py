import sys
import os
from typing import Any, List, Mapping
from vllm import RequestOutput, SamplingParams
from . import prompts


sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever, Augmenter, VLLM
from ragoo.utils import ResponseMetadata
from collections import defaultdict
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk


class ElasticsearchBM25Retriever(Retriever):
    """    
    If using Python3.12 patch `compat.py` as follows

    try:
        from collections.abs import Mapping
    except ImportError:
        from collections import Mapping

    to

    from collections.abc import Mapping
    """

    def __init__(self, index_name="ircot_docs", host="http://localhost:9200", k=6):
        """
        Get from: wget https://artifacts.elastic.co/downloads/elasticsearch/elasticsearch-7.10.2-linux-x86_64.tar.gz

        cd elasticsearch-7.10.2
        ./bin/elasticsearch
        """
        self.client = Elasticsearch(hosts=[host])
        self.index_name = index_name
        self.k = k

        if not self.client.indices.exists(index=self.index_name):
            self.client.indices.create(
                index=self.index_name,
                body={
                    "mappings": {
                        "properties": {
                            "content": {"type": "text", "similarity": "BM25"},
                            "id": {"type": "keyword"},
                        }
                    }
                },
            )

    def reset(self):
        if self.client.indices.exists(index=self.index_name):
            self.client.indices.delete(index=self.index_name)

        self.client.indices.create(
            index=self.index_name,
            body={
                "mappings": {
                    "properties": {
                        "content": {"type": "text", "similarity": "BM25"},
                        "id": {"type": "keyword"},
                    }
                }
            },
        )

    def add(self, documents, ids=None):
        self.reset()  # Delete + recreate the index

        if ids is None:
            ids = [str(i) for i in range(len(documents))]

        actions = [
            {
                "_index": self.index_name,
                "_id": doc_id,
                "_source": {"id": doc_id, "content": doc},
            }
            for doc, doc_id in zip(documents, ids)
        ]
        bulk(self.client, actions)
        print("added documents to Elasticsearch index")

    @ragoo.make
    def query(self, query_texts, *args, **kwargs):
        results = []
        print("Querying Elasticsearch index...")
        for query in query_texts:
            if isinstance(query, list) or isinstance(query, tuple):
                query = query[0]
            print(f"Query: {query}")
            res = self.client.search(
                index=self.index_name,
                size=self.k,
                body={"query": {"match": {"content": query}}},
            )
            print(f"Response: {res}")
            docs = [hit["_source"]["content"] for hit in res["hits"]["hits"]]
            print(f"Docs: {docs}")
            results.append(docs)
        return results


class IRCoTRetriever(ChromaRetriever):
    def __init__(self, k: int = 6, *args: Any, **kwargs: dict[str, Any]):
        super().__init__(*args, **kwargs)
        self.k = k

    @ragoo.make
    def query(self, data, *args: Any, **kwargs: Mapping[str, Any]) -> List[List[str]]:
        if (
            isinstance(data[0], list)
            and len(data[0]) == 2
            and isinstance(data[0][0], str)
        ):
            query_texts = [item[0] for item in data]
        else:
            query_texts = data[0]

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
    ) -> List[str]:
        results = []
        for response, req_id in zip(responses, request_ids):
            self.thoughts[req_id].append(response[0])
            results.append(response)

        return results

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

        return results


class IRCoTGenerator(VLLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @ragoo.make
    def generate(
        self,
        *args,
        **kwargs,
    ):
        """
        Generate text from the vLLM model. All params forwarded to vllm.LLM.generate.
        """
        sampling_params = SamplingParams(
            min_tokens=3,
            max_tokens=50,
            temperature=0.0
        )
        output = self.llm.generate(*args, sampling_params=sampling_params, use_tqdm=False, **kwargs)
        if isinstance(output, RequestOutput):
            completion_text = output.outputs[0].text
            total_completion_tokens = len(output.outputs[0].token_ids)
            total_prompt_tokens = len(output.prompt_token_ids)
            return [
                (
                    completion_text,
                    ResponseMetadata(
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                    ).__dict__,
                )
            ]

        total_prompt_tokens = 0
        total_completion_tokens = 0
        completions = []
        for response in output:
            completions.append(response.outputs[0].text)
            total_completion_tokens += len(response.outputs[0].token_ids)
            total_prompt_tokens += len(response.prompt_token_ids)
        return [
            (
                c,
                ResponseMetadata(
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                ).__dict__,
            )
            for c in completions
        ]


class IRCoT:
    def __init__(self, path: str = "./chroma_db"):
        self.retriever = IRCoTRetriever(path=path)
        self.augmenter = IRCoTAugmenter()
        self.generator = IRCoTGenerator(
            model="meta-llama/Meta-Llama-3-8B-Instruct", enforce_eager=True
        )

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
        current_thought = [query]

        for step in range(steps):
            if verbose:
                print(f"Step {step + 1}/{steps}")

            relevant_docs = self.retriever.query([current_thought]).get()
            if verbose:
                print(f"\nRelevant docs: {relevant_docs}")
            prompt = self.augmenter.generate_prompt(
                relevant_docs, [query], [request_id]
            ).get()

            if verbose:
                print(f"\nPrompt: {prompt}")

            response = self.generator.generate(prompt).get()
            if verbose:
                print(f"\nResponse: {response}")

            current_thought = self.augmenter.add_thought(response, [request_id]).get()[
                0
            ]
            if verbose:
                print(f"\nThought: {current_thought}")

            # If the answer is found, break the loop
            if "answer is:" in str(current_thought):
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
