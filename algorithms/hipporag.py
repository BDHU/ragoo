import sys
import os
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import chromadb.utils.embedding_functions as embedding_functions

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import GoogleGenerator, ChromaRetriever, Augmenter, Retriever, VLLM


class HippoRAG:
    def __init__(self, docs, similarity_threshold=0.9):
        self.passages = docs
        self.similarity_threshold = similarity_threshold
        self.kg = nx.Graph()
        self.noun_phrase_index = {}
        self.p_matrix = None

        ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
            api_key=os.environ["GOOGLE_KEY"]
        )

        self.retriever = ChromaRetriever(
            collection_name="hippo_rag_documents",
            embedding_function=ef,
        )
        self.retriever.collection.add(
            documents=docs, ids=[str(i) for i in range(len(docs))]
        )

        self.entity_retriever = ChromaRetriever(
            collection_name="hippo_rag_entities",
            embedding_function=ef,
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

    def compute_p_matrix(self):
        self.hippo_rag.p_matrix = np.zeros(
            (len(self.hippo_rag.kg.nodes), len(self.hippo_rag.passages))
        )
        # Meant for ASCII characters.
        for i, passage in enumerate(self.hippo_rag.passages):
            passage = passage.lower()
            for node in self.hippo_rag.kg.nodes:
                self.hippo_rag.p_matrix[self.hippo_rag.noun_phrase_index[node], i] = (
                    passage.count(node)
                )


class HippoRAGRetriever(Retriever):
    def __init__(self, hippo_rag: HippoRAG):
        self.hippo_rag = hippo_rag
        self.alpha = 0.5  # PPR Damping factor

    def get_init_params(self):
        return {"hippo_rag": self.hippo_rag}

    def get_class_path(self):
        return os.path.abspath(sys.modules[self.__class__.__module__].__file__)

    @ragoo.make
    def get_query_nodes(self, query):
        """
        Returns the nodes that match the given query.
        """
        noun_phrases = list(map(str.strip, query.strip().split(",")))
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
    def __init__(self, docs):
        self.hippo_rag = HippoRAG(docs=docs)
        self.hippo_rag_indexer = HippoRAGIndexer(self.hippo_rag)
        self.hippo_rag_retriever = HippoRAGRetriever(self.hippo_rag)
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
        self.augmenter = Augmenter()
        self.llm = VLLM(model="meta-llama/Llama-3.2-1B-Instruct")

    def __call__(self, query, k=5):
        subbed_query = self.augmenter.regex_sub(query, r"[^a-zA-Z0-9 '-]", "")
        formatted_prompt = self.augmenter.format(
            subbed_query, "Retrieve the key noun phrases of the following question: {}"
        )

        noun_phrases = self.np_generator(formatted_prompt)
        query_nodes = self.hippo_rag_retriever.get_query_nodes(noun_phrases)
        ranked_nodes = self.hippo_rag_retriever.personalized_pagerank(query_nodes)

        retrieved_passages = self.hippo_rag_retriever.retrieve(ranked_nodes, k)
        formatted_passages = self.augmenter.format(retrieved_passages, "Passage: {}")
        combined_passages = self.augmenter.join(formatted_passages, "\n\n")

        query_prompt = self.augmenter.concat(combined_passages, "\n\nQuery: {}")
        formatted_query = self.augmenter.format(query_prompt, subbed_query)
        final_prompt = self.augmenter.concat(formatted_query, "\n\nAnswer:")

        return self.llm.generate(final_prompt)

    def index(self):
        self.hippo_rag_indexer.initialize_passages()
        self.hippo_rag_indexer.update_entities()
        self.hippo_rag_indexer.compute_p_matrix()
        self.hippo_rag_indexer.add_synonymy_edges()

    def show_graph(self):
        graph = self.hippo_rag.kg
        pos = nx.spring_layout(graph)
        nx.draw(graph, pos, with_labels=True)
        edge_labels = nx.get_edge_attributes(graph, "relation")
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=8)
        plt.show()
