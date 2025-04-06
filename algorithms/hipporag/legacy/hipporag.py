from itertools import chain
import re
import sys
import os
import types
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

workspace_dir = os.environ["WORKSPACE_DIR"]
sys.path.append(workspace_dir)

import ragoo
from ragoo import GoogleGenerator, ChromaRetriever, Augmenter, Retriever, VLLM
from algorithms.hipporag import prompts


def entity_retriever(
    collection_name="hipporag", path=f"{workspace_dir}/tests/hipporag/chroma_db"
):
    return ChromaRetriever(
        collection_name=collection_name,
        path=path,
        metadata={"hnsw:space": "cosine"},
    )


class NeGenerator(GoogleGenerator):
    def __init__(self, *args, **kwargs) -> None:
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }
        self.args = args
        self.kwargs = kwargs
        super().__init__(*args, **kwargs)

    @ragoo.make
    def extract_named_entities(self, passage):
        prompt = "Now extract the named entities from the following passage. Passage: {}".format(
            passage
        )
        response = self.generate(prompt).get().strip()
        return [e.strip().lower() for e in response.split(",") if e.strip()]


ne_generator = NeGenerator(
    API_KEY=os.environ["GOOGLE_KEY"],
    system_instruction=prompts.ne_system_instructions,
)


@ragoo.make
def generate_prompt(self, documents, query):
    documents_str = "\n".join(
        "Passage {}:\n{}".format(i + 1, doc) for i, doc in enumerate(documents)
    )
    return "Passages:\n{}\n\nQuery:\n{}\n\nAnswer:".format(documents_str, query)


class HippoRAGIndexer:
    def __init__(
        self,
        passages,
        similarity_threshold,
        kg,
        noun_phrase_index,
    ):
        self.passages = passages
        self.similarity_threshold = similarity_threshold
        self.kg = kg
        self.noun_phrase_index = noun_phrase_index
        self.p_matrix = None
        self.entity_retriever = entity_retriever()
        self.nodes = set()

        self.triple_generator = GoogleGenerator(
            API_KEY=os.environ["GOOGLE_KEY"],
            system_instruction=prompts.triples_system_instruction,
        )

    def initialize_passages(self):
        for passage in self.passages:
            ne = ne_generator.extract_named_entities(passage).get()
            ne_str = ", ".join([e.strip() for e in ne if e.strip()])
            self.extract_triples(passage, ne_str)

    def extract_triples(self, passage, named_entities):
        prompt = (
            "Now use the named entities below to help you extract triples from the passage.\n\n"
            f"Named Entities:\n{named_entities}\n\n"
            f"Passage:\n{passage}\n\n"
            "Triples:\n"
        )

        response = self.triple_generator.generate(prompt).get().strip()

        for line in response.splitlines():
            line = line.strip()
            if not line:
                continue

            try:
                parts = [part.strip().lower() for part in line.split(",")]
                if len(parts) == 3:
                    subject, relation, object_ = parts
                    self.nodes.update([subject, object_])
                    self.kg.add_edge(subject, object_, relation=relation)
            except Exception as e:
                print(f"An error has ocurred: {e}")

    def update_entities(self):
        documents = []
        ids = []

        for node in self.kg.nodes:
            if node not in self.noun_phrase_index:
                self.noun_phrase_index[node] = len(self.noun_phrase_index)
                documents.append(node)
                ids.append(str(self.noun_phrase_index[node]))

        self.entity_retriever.collection.add(documents=documents, ids=ids)

    def add_synonymy_edges(self):
        nodes = self.nodes
        documents_by_group = [
            [result["document"] for result in result_group]
            for result_group in self.entity_retriever.similarity_search(
                list(nodes), self.similarity_threshold
            ).get()
        ]

        for node, documents_by_group in zip(nodes, documents_by_group):
            for synonym in documents_by_group:
                edge = self.kg.get_edge_data(node, synonym)
                if node != synonym and (
                    edge is None or edge.get("relation") != "synonym"
                ):
                    self.kg.add_edge(node, synonym, relation="synonym")

    def compute_p_matrix(self):
        self.p_matrix = np.zeros((len(self.nodes), len(self.passages)))

        node_to_index = {node: idx for idx, node in enumerate(self.nodes)}
        self.noun_phrase_index.update(node_to_index)

        for i, passage in enumerate(self.passages):
            passage_lower = passage.lower()

            for node in self.nodes:
                pattern = r"\b" + re.escape(node) + r"\b"
                count = len(re.findall(pattern, passage_lower, flags=re.IGNORECASE))

                if count > 0:
                    row = self.noun_phrase_index[node]
                    self.p_matrix[row, i] = count


class HippoRAGRetriever(Retriever):
    def __init__(
        self,
        passages,
        kg,
        noun_phrase_index,
        p_matrix,
        alpha=0.5,  # PPR damping factor
    ):
        self.passages = passages
        self.kg = kg
        self.noun_phrase_index = noun_phrase_index
        self.p_matrix = p_matrix
        self.alpha = alpha
        self.entity_retriever = entity_retriever()

    def get_init_params(self):
        return {
            "passages": self.passages,
            "kg": self.kg,
            "noun_phrase_index": self.noun_phrase_index,
            "p_matrix": self.p_matrix,
            "alpha": self.alpha,
        }

    @ragoo.make
    def entity_formatter(self, entities):
        return [e.strip().lower() for e in entities.strip().split(",") if e.strip()]

    @ragoo.make
    def personalized_pagerank(self, top_matches):
        query_nodes = list(set(chain.from_iterable(top_matches["documents"])))
        node_specificity = {}

        for node in self.kg.nodes:
            if node not in self.noun_phrase_index:
                node_specificity[node] = 0.0
                continue

            index = self.noun_phrase_index[node]
            count = np.count_nonzero(self.p_matrix[index])
            node_specificity[node] = 1.0 / count if count > 0 else 0.0

        personalization_weights = {
            node: node_specificity[node]
            for node in query_nodes
            if node_specificity[node] > 0
        }

        total_weight = sum(personalization_weights.values())
        if total_weight > 0:
            personalization = {
                node: weight / total_weight
                for node, weight in personalization_weights.items()
            }
        else:
            personalization = {
                node: 1.0 / self.kg.number_of_nodes() for node in self.kg.nodes()
            }

        scores = nx.pagerank(self.kg, personalization=personalization, alpha=self.alpha)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    @ragoo.make
    def retrieve(self, ranked_nodes, k):
        num_nodes = len(self.noun_phrase_index)
        score_vec = np.zeros((num_nodes, 1))
        for node, score in ranked_nodes:
            if node in self.noun_phrase_index:
                row = self.noun_phrase_index[node]
                score_vec[row, 0] = score

        passage_scores = (score_vec.T @ self.p_matrix).flatten()

        k = min(k, len(self.passages))
        top_indices = np.argsort(passage_scores)[-k:]
        return [self.passages[i] for i in top_indices]


class HippoRAGAlgorithm:
    def __init__(self, docs, similarity_threshold=0.8):
        self.passages = docs
        self.kg = nx.Graph()
        self.noun_phrase_index = {}
        self.p_matrix = None

        self.indexer = HippoRAGIndexer(
            passages=self.passages,
            similarity_threshold=similarity_threshold,
            kg=self.kg,
            noun_phrase_index=self.noun_phrase_index,
        )

        self.index()

        self.retriever = HippoRAGRetriever(
            passages=self.passages,
            kg=self.kg,
            noun_phrase_index=self.noun_phrase_index,
            p_matrix=self.p_matrix,
        )

        self.augmenter = Augmenter()
        self.augmenter.generate_prompt = types.MethodType(
            generate_prompt, self.augmenter
        )

        self.llm = VLLM(model="meta-llama/Llama-3.2-1B-Instruct")

    def __call__(self, query, k=5):
        query = re.sub(r"[^a-zA-Z0-9 '-,.]", "", query)
        entities = ne_generator.extract_named_entities(query)
        top_matches = self.retriever.entity_retriever.query(
            query_texts=entities, n_results=1, include=["documents"]
        )
        ranked_nodes = self.retriever.personalized_pagerank(top_matches)
        retrieved_passages = self.retriever.retrieve(ranked_nodes, k)
        final_prompt = self.augmenter.generate_prompt(retrieved_passages, query)
        return self.llm.generate(final_prompt)

    def index(self):
        self.indexer.initialize_passages()
        self.indexer.update_entities()
        self.indexer.compute_p_matrix()
        self.indexer.add_synonymy_edges()
        self.p_matrix = self.indexer.p_matrix

    def show_graph(self):
        graph = self.kg
        pos = nx.spring_layout(graph)
        nx.draw(graph, pos, with_labels=True)
        edge_labels = nx.get_edge_attributes(graph, "relation")
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=8)
        plt.show()
