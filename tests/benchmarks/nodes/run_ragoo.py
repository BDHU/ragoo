import argparse
import sys, os
import types


sys.path.append(os.environ["WORKSPACE_DIR"])


import ragoo
from ragoo import ChromaRetriever, VLLM
from data.dataloader import load_c4_articles
from tests.benchmarks.nodes.components import LLaMaCPP, AugmenterRAGOO


current_dir = os.path.dirname(os.path.abspath(__file__))

retriever1 = ChromaRetriever(
    path=f"{current_dir}/chroma_db_ret1", collection_name="ret1"
)
retriever2 = ChromaRetriever(
    path=f"{current_dir}/chroma_db_ret2", collection_name="ret2"
)

docs = load_c4_articles("/home/luis/c4/realnewslike", 5_000)
ids = [str(i) for i in range(len(docs))]
retriever1.add(ids=ids, documents=docs)
retriever2.add(ids=ids, documents=docs)


@ragoo.make
def query_helper(self, query_texts):
    documents = self.query(query_texts=query_texts, n_results=5).get()["documents"][0]
    documents = [doc.replace('"', "").replace("'", "") for doc in documents]
    return documents

def gen_graph():
    augmenter = AugmenterRAGOO()
    llama_cpp = LLaMaCPP(model="llama3.1:8b")
    vllm = VLLM(model="meta-llama/Llama-3.1-8B-Instruct")
    retriever1.query_helper = types.MethodType(query_helper, retriever1)
    retriever2.query_helper = types.MethodType(query_helper, retriever2)

    # Build graph
    query = "What is the capital of Ethiopia?"

    retrieved_results = retriever1.query_helper(query)
    augmented_text = augmenter.generate_prompt(retrieved_results)
    thought = llama_cpp.generate_response(augmented_text)
    retrieved_results2 = retriever2.query_helper(thought)
    return vllm.generate(retrieved_results2)


if __name__ == "__main__":
    result = gen_graph()
    rag_calling = ragoo.get_rag(result)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--option", choices=["retriever", "generator", "control"], required=True
    )
    args = parser.parse_args()

    import orchestration.orchestrator as orchestrator

    server_script = f""". ~/miniconda3/etc/profile.d/conda.sh && conda activate ragoo && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']}"""
    orchestrator.run(
        rag_calling,
        config_path=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), f"{args.option}.json"
        ),
        server_script=server_script,
    )
