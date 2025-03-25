import sys
import os
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from . import prompts

workspace_dir = os.environ["WORKSPACE_DIR"]
sys.path.append(workspace_dir)

import ragoo
from ragoo import GoogleGenerator, ChromaRetriever, Augmenter, Retriever, VLLM


def entity_retriever(
    collection_name="hipporag", path=f"{workspace_dir}/tests/hipporag/chroma_db"
):
    return ChromaRetriever(
        collection_name=collection_name,
        path=path,
        metadata={"hnsw:space": "cosine"},
    )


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

        self.triple_generator = GoogleGenerator(
            API_KEY=os.environ["GOOGLE_KEY"],
            system_instruction=prompts.triple_gen_system_instruction,
        )

    def initialize_passages(self, batch_size=3):
        for i in range(0, len(self.passages), batch_size):
            batch = self.passages[i : i + batch_size]
            batch_triples = self.extract_triples(batch)
            for subject, relation, obj in batch_triples:
                self.kg.add_edge(subject, obj, relation=relation)

    def extract_triples(self, passages):
        response = (
            self.triple_generator.generate(
                prompts.triple_gen_template_prompt.format(
                    "\n\nPassage: ".join(passages)
                ),
                text_only=True
            )
            .get()
            .strip()
        )
        lines = response.split("\n")
        triples = []

        for line in lines:
            line = line.strip()
            if line:
                try:
                    triple = tuple(map(lambda s: s.strip().lower(), line.split(",")))
                    if len(triple) == 3:
                        triples.append(triple)
                except ValueError:
                    continue

        return triples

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
        nodes = list(self.kg.nodes)
        results = self.entity_retriever.similarity_search(
            nodes, self.similarity_threshold
        ).get()

        for node, result in zip(nodes, results):
            for synonym in result:
                target = synonym["document"]
                if (
                    node == target
                    or self.kg.has_edge(node, target)
                    and self.kg.get_edge_data(node, target).get("relation") == "synonym"
                ):
                    continue
                self.kg.add_edge(node, target, relation="synonym")

    def compute_p_matrix(self):
        self.p_matrix = np.zeros((len(self.kg.nodes), len(self.passages)))
        # Meant for ASCII characters.
        for i, passage in enumerate(self.passages):
            passage = passage.lower()
            for node in self.kg.nodes:
                self.p_matrix[self.noun_phrase_index[node], i] = passage.count(node)


class HippoRAGRetriever(Retriever):
    def __init__(
        self,
        passages,
        similarity_threshold,
        kg,
        noun_phrase_index,
        p_matrix,
        alpha=0.5,  # PPR damping factor
    ):
        self.passages = passages
        self.similarity_threshold = similarity_threshold
        self.kg = kg
        self.noun_phrase_index = noun_phrase_index
        self.p_matrix = p_matrix
        self.alpha = alpha
        self.entity_retriever = entity_retriever()

    def get_init_params(self):
        return {
            "passages": self.passages,
            "similarity_threshold": self.similarity_threshold,
            "kg": self.kg,
            "noun_phrase_index": self.noun_phrase_index,
            "p_matrix": self.p_matrix,
            "alpha": self.alpha,
        }

    def get_class_path(self):
        return os.path.abspath(sys.modules[self.__class__.__module__].__file__)

    @ragoo.make
    def noun_phrase_formatter(self, query):
        return list(map(str.strip, query.strip().split(",")))

    @ragoo.make
    def get_query_nodes(self, noun_phrases):
        """
        Returns the nodes that match the given query.
        """
        query_nodes = set()
        for noun_phrase in noun_phrases:
            for node in noun_phrase:
                query_nodes.add(node["document"])

        return list(query_nodes)

    @ragoo.make
    def personalized_pagerank(self, query_nodes):
        node_specificity = {}
        for node in self.kg.nodes:
            if node not in self.noun_phrase_index:
                node_specificity[node] = 0.0
                continue

            index = self.noun_phrase_index[node]
            count = np.count_nonzero(self.p_matrix[index])

            if count == 0:
                node_specificity[node] = 0.0
            else:
                node_specificity[node] = 1.0 / count

        personalization = {
            node: node_specificity[node] if node in query_nodes else 0.0
            for node in self.kg.nodes
        }

        total_weight = sum(personalization.values())
        if total_weight > 0:
            personalization = {
                node: weight / total_weight for node, weight in personalization.items()
            }

        scores = nx.pagerank(self.kg, personalization=personalization, alpha=self.alpha)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    @ragoo.make
    def retrieve(self, ranked_nodes, k):
        num_cols = self.p_matrix.shape[1]
        if len(self.passages) != num_cols:
            raise ValueError(
                f"Size mismatch: p_matrix has {num_cols} columns, "
                f"but len(self.passages) is {len(self.passages)}."
            )

        p_matrix_copy = self.p_matrix.copy()

        for node, score in ranked_nodes:
            if node not in self.noun_phrase_index:
                continue
            index = self.noun_phrase_index[node]
            p_matrix_copy[index, :] *= score

        column_sums = p_matrix_copy.sum(axis=0)
        k = min(k, num_cols)

        top_k_indices = np.argsort(column_sums)[-k:]
        return [self.passages[i] for i in top_k_indices]


class HippoRAGAlgorithm:
    def __init__(self, docs, similarity_threshold=0.8):
        self.passages = docs
        self.kg = nx.Graph()
        self.noun_phrase_index = {}
        self.p_matrix = None
        self.similarity_threshold = similarity_threshold

        self.indexer = HippoRAGIndexer(
            passages=self.passages,
            similarity_threshold=similarity_threshold,
            kg=self.kg,
            noun_phrase_index=self.noun_phrase_index,
        )

        self.index()

        self.retriever = HippoRAGRetriever(
            passages=self.passages,
            similarity_threshold=similarity_threshold,
            kg=self.kg,
            noun_phrase_index=self.noun_phrase_index,
            p_matrix=self.p_matrix,
        )

        self.augmenter = Augmenter()
        self.llm = VLLM(model="meta-llama/Llama-3.2-1B-Instruct")
        self.np_generator = GoogleGenerator(
            API_KEY=os.environ["GOOGLE_KEY"],
            system_instruction=prompts.noun_phrase_system_instruction,
        )

    def __call__(self, query, k=5):
        subbed_query = self.augmenter.regex_sub(query, r"[^a-zA-Z0-9 '-,.]", "")
        formatted_prompt = self.augmenter.format(
            subbed_query, "Retrieve the key noun phrases of the following question: {}"
        )

        raw_noun_phrases = self.np_generator.generate(formatted_prompt, text_only=True)
        noun_phrases = self.retriever.noun_phrase_formatter(raw_noun_phrases)
        top_noun_phrases = self.retriever.entity_retriever.similarity_search(
            noun_phrases, self.similarity_threshold
        )
        query_nodes = self.retriever.get_query_nodes(top_noun_phrases)
        ranked_nodes = self.retriever.personalized_pagerank(query_nodes)

        retrieved_passages = self.retriever.retrieve(ranked_nodes, k)
        formatted_passages = self.augmenter.format(retrieved_passages, "Passage: {}")
        combined_passages = self.augmenter.join(formatted_passages, "\n\n")

        query_prompt = self.augmenter.concat(combined_passages, "\n\nQuery: {}")
        formatted_query = self.augmenter.format(query_prompt, subbed_query)
        final_prompt = self.augmenter.concat(formatted_query, "\n\nAnswer:")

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
