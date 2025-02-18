import sys, os
import pprint
import types

from vllm import LLM, SamplingParams

sys.path.append(os.environ["WORKSPACE_DIR"])

import chromadb.utils.embedding_functions as embedding_functions

import ragoo
from ragoo import GoogleGenerator, ChromaRetriever, Augmenter, VLLM

def gen_graph():
    google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
        api_key=os.environ["GOOGLE_KEY"]
    )

    retriever = ChromaRetriever(embedding_function=google_ef)

    augmenter = Augmenter()

    passages = [
        "The Lost Gravity was manufactured by Mack Rides.",
        "Mack Rides is a German company that manufactures roller coasters and other amusement rides.",
        "Sushi is a Japanese dish of prepared vinegared rice.",
    ]
    data_ids = [f"doc_{i}" for i in range(len(passages))]
    retriever.add(data=passages, ids=data_ids)

    # build graph
    query = "In what country was Lost Gravity manufactured?"
    
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.95,
    )
    llm = LLM(model="meta-llama/Llama-3.2-1B-Instruct")
    llm = VLLM(llm=llm)
    @ragoo.make
    def query_helper(self, query, n_results=1):
        return self.query(query_texts=query, n_results=n_results).get()["documents"][0][0]


    retriever.query_helper = types.MethodType(query_helper, retriever)
    retrieved_results = retriever.query_helper(query=query, n_results=1)
    template = "Here is the retrieve context: {}."
    augmented_text = augmenter.format(template, retrieved_results)
    
    result = llm.generate(augmented_text, sampling_params)
    print(result)
    return result

if __name__ == "__main__":
    result = gen_graph()
    rag_calling = ragoo.get_rag(result)
    import orchestration.orchestrator as orchestrator
    workspace_dir = os.environ['WORKSPACE_DIR']
    orchestrator.run(rag_calling, config_file=workspace_dir+"/tests/vllm_config.txt")
