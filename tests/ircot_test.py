import sys
import os
import chromadb.utils.embedding_functions as embedding_functions

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever
from algorithms.ircot import ircot

google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
    api_key=os.environ["GOOGLE_KEY"]
)

retriever = ChromaRetriever(embedding_function=google_ef)
passages = [
    "The Lost Gravity was manufactured by Mack Rides.",
    "Mack Rides is a German company that manufactures roller coasters and other amusement rides.",
    "Sushi is a Japanese dish of prepared vinegared rice.",
]
data_ids = [f"doc_{i}" for i in range(len(passages))]
retriever.add(data=passages, ids=data_ids)


result, final_passages = ircot(
    "In what country was Lost Gravity manufactured?", retriever, top_k=1, max_steps=5
)
print("========================")
print(result)

ragoo.show_graph(result[-1])