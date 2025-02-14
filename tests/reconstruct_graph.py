import sys, os
import pprint
import types

sys.path.append(os.environ["WORKSPACE_DIR"])

import chromadb.utils.embedding_functions as embedding_functions

import ragoo
from ragoo import GoogleGenerator, ChromaRetriever, Augmenter

# 1. Initialize the generator
google_gen = GoogleGenerator(
    API_KEY=os.environ["GOOGLE_KEY"],
)
google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
    api_key=os.environ["GOOGLE_KEY"]
)

google_gen_2 = GoogleGenerator(
    API_KEY=os.environ["GOOGLE_KEY"],
)

# 2. Initialize the retriever
retriever = ChromaRetriever(embedding_function=google_ef)

# 3. Initialize the augmenter
augmenter = Augmenter()
augmenter2 = Augmenter()


# 4. Add data to the retriever
passages = [
    "The Lost Gravity was manufactured by Mack Rides.",
    "Mack Rides is a German company that manufactures roller coasters and other amusement rides.",
    "Sushi is a Japanese dish of prepared vinegared rice.",
]
data_ids = [f"doc_{i}" for i in range(len(passages))]
retriever.add(data=passages, ids=data_ids)

# # test generator and retriever info print
# print("============ Generator info ============")
# pprint.pprint(google_gen.get_init_params())

# print("============ Retriever info ============")
# pprint.pprint(retriever.get_init_params())

# build graph
query = "In what country was Lost Gravity manufactured?"


# # query helper
@ragoo.make
def query_helper(self, query, n_results=1):
    return self.query(query_texts=query, n_results=n_results).get()["documents"][0][0]


retriever.query_helper = types.MethodType(query_helper, retriever)
retrieved_results = retriever.query_helper(query=query, n_results=1)
template = "Here is the retrieve context: {}."
augmented_text = augmenter.format(template, retrieved_results)
augmented_text2 = augmenter2.format(template, augmented_text)
# result = google_gen(augmented_text)
result = google_gen(augmented_text2)

print("============ Graph ============")
rag_calling = ragoo.get_rag(result)
for r in rag_calling:
    pprint.pprint(r)

print("============ Orchestrator ============")
import orchestration.orchestrator as orchestrator

orchestrator.run(rag_calling)
