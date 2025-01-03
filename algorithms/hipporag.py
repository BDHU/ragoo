import sys
import os
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo

from ragoo import GoogleGenerator, ChromaRetriever


class HippoRAG:
    def __init__(self, embedding_function, retriever):
        self.kg = nx.Graph()
        self.p_matrix = None
        self.ef = embedding_function
        self.noun_phrase_index = {}
        self.similarity_threshold = 0.9
        self.retriever = retriever
        self.passages = []
        self.entity_retriever = ChromaRetriever(
            collection_name="hippo_rag_entities",
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )


class HippoRAGIndexer:
    def __init__(self, hippo_rag: HippoRAG):
        self.hippo_rag = hippo_rag
        self.triple_generator = GoogleGenerator(
            API_KEY=os.environ["GOOGLE_KEY"],
            system_instruction=(
                "Extract key noun phrases and relationships in the form of triples (subject, relation, object):\n"
                "Here are a few examples:\n"
                "Passage: 'Albert Einstein developed the theory of relativity.'\n"
                "Triples:\n"
                "Albert Einstein, developed, theory of relativity\n\n"
                "Passage: 'Marie Curie discovered radium and polonium.'\n"
                "Triples:\n"
                "Marie Curie, discovered, radium\n"
                "Marie Curie, discovered, polonium\n\n"
                "Passage: 'Isaac Newton formulated the laws of motion.'\n"
                "Triples:\n"
                "Isaac Newton, formulated, laws of motion"
            ),
        )

    def initialize_passages(self):
        self.hippo_rag.passages = self.hippo_rag.retriever.collection.get()["documents"]

        for passage in self.hippo_rag.passages:
            triples = self.extract_triples([passage])
            for subject, relation, obj in triples:
                self.hippo_rag.kg.add_edge(subject, obj, relation=relation)

    def extract_triples(self, passage):
        prompt = f"""
        Extract triples from the following passage:
        Passage: {passage}
        Reply with the triples only. Do NOT mention if its inferred or not. 
        Triples:
        """
        response = self.triple_generator(prompt).get().strip()
        lines = response.split("\n")
        triples = []

        for line in lines:
            if line.strip():
                try:
                    triple = tuple(map(str.strip, line.split(",")))
                    triples.append(tuple(map(str.lower, triple)))
                except ValueError:
                    continue

        return triples

    @ragoo.make
    def update_entities(self):
        documents = []
        ids = []

        for node in self.hippo_rag.kg.nodes:
            if node not in self.hippo_rag.noun_phrase_index:
                self.hippo_rag.noun_phrase_index[node] = len(
                    self.hippo_rag.noun_phrase_index
                )
                documents.append(node)
                ids.append(str(self.hippo_rag.noun_phrase_index[node]))

        self.hippo_rag.entity_retriever.collection.add(documents=documents, ids=ids)

    def add_synonymy_edges(self):
        nodes = list(self.hippo_rag.kg.nodes)
        results = self.hippo_rag.entity_retriever.similarity_search(
            nodes, self.hippo_rag.similarity_threshold
        )

        for node, result in zip(nodes, results):
            for synonym in result:
                if synonym["document"] != node:
                    self.hippo_rag.kg.add_edge(
                        node, synonym["document"], relation="synonym"
                    )

    @ragoo.make
    def compute_p_matrix(self):
        self.hippo_rag.p_matrix = np.zeros(
            (len(self.hippo_rag.kg.nodes), len(self.hippo_rag.passages))
        )
        # Meant for ASCII characters.
        for i, passage in enumerate(self.hippo_rag.passages):
            passage = passage.lower()
            for node in self.hippo_rag.kg.nodes:
                self.hippo_rag.p_matrix[
                    self.hippo_rag.noun_phrase_index[node], i
                ] = passage.count(node)


class HippoRAGRetriever:
    def __init__(self, hippo_rag: HippoRAG):
        self.hippo_rag = hippo_rag
        self.np_generator = GoogleGenerator(
            API_KEY=os.environ["GOOGLE_KEY"],
            system_instruction=(
                "Extract the key noun phrases in the following question: {query}\n"
                "Here is an example:\n"
                "Question: 'Who developed the theory of relativity?'\n"
                "Noun Phrases: who, developed, theory of relativity\n"
                "Provide the noun phrases ONLY, separated by commas."
            ),
        )
        self.alpha = 0.5  # PPR Damping factor

    def get_query_nodes(self, query):
        """
        Returns the nodes that match the given query.
        """
        response = self.np_generator(
            f"Retrieve the key noun phrases of the following Question: {query}"
        ).get()

        noun_phrases = list(map(str.strip, response.strip().split(",")))
        results = self.hippo_rag.entity_retriever.similarity_search(
            noun_phrases, self.hippo_rag.similarity_threshold
        )

        query_nodes = set()
        for result in results:
            for node in result:
                query_nodes.add(node["document"])

        return query_nodes

    @ragoo.make
    def personalized_pagerank(self, query_nodes):
        node_specificity = {
            node: 1
            / np.count_nonzero(
                self.hippo_rag.p_matrix[self.hippo_rag.noun_phrase_index[node]]
            )
            for node in self.hippo_rag.kg.nodes
        }

        personalization = {
            node: node_specificity[node] if node in query_nodes else 0
            for node in self.hippo_rag.kg.nodes
        }

        total_weight = sum(personalization.values())
        if total_weight > 0:
            personalization = {
                node: weight / total_weight for node, weight in personalization.items()
            }

        scores = nx.pagerank(
            self.hippo_rag.kg, personalization=personalization, alpha=self.alpha
        )
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    @ragoo.make
    def retrieve(self, ranked_nodes, k):
        p_matrix_copy = self.hippo_rag.p_matrix.copy()

        for node, score in ranked_nodes:
            index = self.hippo_rag.noun_phrase_index[node]
            p_matrix_copy[index, :] *= score

        top_k_indices = np.argsort(p_matrix_copy.sum(axis=0))[-k:]
        return [self.hippo_rag.passages[i] for i in top_k_indices]


class HippoRAGAlgorithm:
    def __init__(self, embedding_function, retriever):
        self.hippo_rag = HippoRAG(embedding_function, retriever)
        self.hippo_rag_indexer = HippoRAGIndexer(self.hippo_rag)
        self.hippo_rag_retriever = HippoRAGRetriever(self.hippo_rag)

    def __call__(self, query, k):
        query_nodes = self.hippo_rag_retriever.get_query_nodes(query)
        ranked_nodes = self.hippo_rag_retriever.personalized_pagerank(query_nodes).get()
        return self.hippo_rag_retriever.retrieve(ranked_nodes, k)

    def index(self):
        self.hippo_rag_indexer.initialize_passages()
        self.hippo_rag_indexer.update_entities().get()
        self.hippo_rag_indexer.compute_p_matrix().get()
        self.hippo_rag_indexer.add_synonymy_edges()

    def get_kg(self):
        return self.hippo_rag.kg

    def show_graph(self):
        graph = self.get_kg()
        pos = nx.spring_layout(graph)
        nx.draw(graph, pos, with_labels=True)
        edge_labels = nx.get_edge_attributes(graph, "relation")
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=8)
        plt.show()
