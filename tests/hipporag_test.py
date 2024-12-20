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
    "The World Cup is a global soccer competition held every four years.",
    "The 2026 World Cup will be hosted by the United States, Canada, and Mexico.",
    "Stanford University is located in California.",
    "California is a state in the United States known for its notable stadiums, such as Los Angeles Stadium.",
    "Los Angeles Stadium will host the FIFA World Cup 2026 fixtures, including five group-stage matches, two Round of 32 ties, and a quarter-final.",
]

retriever = ChromaRetriever(
    embedding_function=google_ef, collection_name="hippo_rag_passages"
)
data_ids = [str(i) for i in range(len(passages))]
retriever.collection.add(documents=passages, ids=data_ids)

hrag = HippoRAGAlgorithm(embedding_function=google_ef, retriever=retriever)
hrag.index()
query = "Which Stanford professor studies the neuroscience of Alzheimer's?"
passages = hrag(query=query, k=3)
google_gen = GoogleGenerator(API_KEY=os.environ["GOOGLE_KEY"])

for query in [
    "Which Stanford professor studies the neuroscience of Alzheimer's?",
    "When will a global soccer competition be partly played (a few matches) at a stadium in California?",
]:
    passages = hrag(query=query, k=4)
    prompt = f'Using the following information: "{passages}", please answer the question: {query}'
    result = google_gen(prompt)
    print("========================")
    print("Prompt:", prompt)
    print("Answer:", result)

hrag.show_graph()
