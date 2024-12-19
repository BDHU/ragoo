import sys
import os

import chromadb.utils.embedding_functions as embedding_functions

sys.path.append(os.environ["WORKSPACE_DIR"])

from ragoo import GoogleGenerator, ChromaRetriever

from algorithms.hipporag import HippoRAGAlgorithm

google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
    api_key=os.environ["GOOGLE_KEY"]
)

passages = [
    "Professor Thomas at Stanford University is a neuroscientist studying Alzheimer's disease.",
    "Alzheimer's disease is a neurodegenerative condition affecting millions worldwide.",
    "The World Cup is a global soccer competition that takes place every four years.",
]

retriever = ChromaRetriever(
    embedding_function=google_ef, collection_name="hippo_rag_passages"
)
data_ids = [str(i) for i in range(len(passages))]
retriever.collection.add(documents=passages, ids=data_ids)

hrag = HippoRAGAlgorithm(embedding_function=google_ef, retriever=retriever)
hrag.index()
query = "Which Stanford professor studies the neuroscience of Alzheimer's?"
passages = hrag(query=query, k=2)
google_gen = GoogleGenerator(API_KEY=os.environ["GOOGLE_KEY"])
prompt = f'Using the following information: "{passages}", please answer the question: {query}'
result = google_gen(prompt)
print("========================")
print(result)
hrag.show_graph()
