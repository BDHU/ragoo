import sys
import os
import networkx as nx
import numpy as np
import chromadb.utils.embedding_functions as embedding_functions
import matplotlib.pyplot as plt

sys.path.append(os.environ["WORKSPACE_DIR"])

from ragoo import GoogleGenerator


def cosine_similarity(a, b):
    a = np.array(a).flatten()
    b = np.array(b).flatten()

    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

similarity_threshold = 0.9

class HippoRAG:
    def __init__(self, embedding_function):
        self.kg = nx.Graph()
        self.p_matrix = None
        self.ef = embedding_function
        self.entity_embeddings = {}
        self.noun_phrase_index = {}
        self.passages = []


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

    def add_to_graph(self, passages):
        self.hippo_rag.passages.extend(passages)

        for passage in passages:
            triples = self.extract_triples([passage])
            for subject, relation, obj in triples:
                self.hippo_rag.kg.add_edge(subject, obj, relation=relation)

        for node in self.hippo_rag.kg.nodes:
            if node not in self.hippo_rag.noun_phrase_index:
                self.hippo_rag.noun_phrase_index[node] = len(
                    self.hippo_rag.noun_phrase_index
                )
            if node not in self.hippo_rag.entity_embeddings:
                self.hippo_rag.entity_embeddings[node] = self.hippo_rag.ef([node])

        self.hippo_rag.p_matrix = np.zeros(
            (len(self.hippo_rag.kg.nodes), len(passages))
        )
        for i, passage in enumerate(passages):
            passage = passage.lower()
            for node in self.hippo_rag.kg.nodes:
                self.hippo_rag.p_matrix[
                    self.hippo_rag.noun_phrase_index[node], i
                ] = passage.count(node)

        for node in self.hippo_rag.kg.nodes:
            for neighbor in self.hippo_rag.kg.nodes:
                if node != neighbor:
                    similarity = cosine_similarity(
                        self.hippo_rag.entity_embeddings[node],
                        self.hippo_rag.entity_embeddings[neighbor],
                    )
                    if similarity >= similarity_threshold:
                        self.hippo_rag.kg.add_edge(node, neighbor, relation="synonymy")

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


class HippoRAGRetriever:
    def __init__(self, hippo_rag: HippoRAG):
        self.hippo_rag = hippo_rag
        self.np_generator = GoogleGenerator(
            API_KEY=os.environ["GOOGLE_KEY"],
            system_instruction=(
                "Extract the key noun phrases in the following question: {query}\n"
                "Here is an example:\n"
                "Question: 'Who developed the theory of relativity?'\n"
                'Noun Phrases: who, developed, theory of relativity\n'
                "Provide the noun phrases ONLY, separated by commas."
            ),
        )

    def get_query_nodes(self, query):
        """
        Returns the nodes that match the given query.
        """
        response = self.np_generator(
            f"Retrieve the key noun phrases of the following Question: {query}"
        ).get()

        noun_phrases = map(str.strip, response.strip().split(","))
        node_scores = {}

        for noun_phrase in noun_phrases:
            noun_phrase_embeddings = self.hippo_rag.ef([noun_phrase])[0]
            for entity, entity_embedding in self.hippo_rag.entity_embeddings.items():
                similarity = cosine_similarity(
                    noun_phrase_embeddings, entity_embedding
                )
                if similarity >= similarity_threshold:
                    node_scores[entity] = similarity

        return node_scores

    def retrieve(self, query, k):
        """
        Retrieves the relevant nodes for the given query using personalized PageRank.
        """
        query_nodes = self.get_query_nodes(query)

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

        alpha = 0.5  # Damping factor
        scores = nx.pagerank(
            self.hippo_rag.kg, personalization=personalization, alpha=alpha
        )
        ranked_nodes = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        p_matrix_copy = self.hippo_rag.p_matrix.copy()
  
        for node, score in ranked_nodes:
            index = self.hippo_rag.noun_phrase_index[node]
            p_matrix_copy[index, :] *= score
        
        top_k_indices = np.argsort(p_matrix_copy.sum(axis=0))[-k:]
        return [self.hippo_rag.passages[i] for i in top_k_indices]


class HippoRAGAlgorithm:
    def __init__(self, embedding_function):
        self.hippo_rag = HippoRAG(embedding_function)
        self.indexer = HippoRAGIndexer(self.hippo_rag)
        self.retriever = HippoRAGRetriever(self.hippo_rag)

    def __call__(self, query, k):
        return self.retriever.retrieve(query, k)

    def index(self, passages):
        self.indexer.add_to_graph(passages)

    def get_kg(self):
        return self.hippo_rag.kg

    def show_graph(self):
        graph = self.get_kg()
        pos = nx.spring_layout(graph)
        nx.draw(graph, pos, with_labels=True)
        edge_labels = nx.get_edge_attributes(graph, "relation")
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=8)
        plt.show()


# HippoRAG Test Example
google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
    api_key=os.environ["GOOGLE_KEY"]
)
hrag = HippoRAGAlgorithm(embedding_function=google_ef)
passages = [
    "Professor Thomas at Stanford University is a neuroscientist studying Alzheimer's disease.",
    "Alzheimer's disease is a neurodegenerative condition affecting millions worldwide.",
    "The World Cup is a global soccer competition that takes place every four years.",
]
hrag.index(passages)
# hrag.show_graph()
query = "Which Stanford professor studies the neuroscience of Alzheimer's?"
passages = hrag(query=query, k=2)
google_gen = GoogleGenerator(API_KEY=os.environ['GOOGLE_KEY'])
prompt = f"Using the following information: \"{passages}\", please answer the question: {query}"
response = google_gen(prompt)
print("========================")
print(response)
