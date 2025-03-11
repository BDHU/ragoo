import sys, os
import types

# from vllm.model_executor.model_loader.weight_utils import safetensors_weights_iterator
# from vllm.worker.model_runner import GPUModelRunnerBase

sys.path.append(os.environ["WORKSPACE_DIR"])

import chromadb.utils.embedding_functions as embedding_functions

import ragoo
from ragoo import ChromaRetriever, Augmenter, VLLM
from tests.benchmarks.benchmark_utils import load_c4_articles


@ragoo.make
def query_helper(self, query, n_results=1):
    return self.query(query_texts=query, n_results=n_results).get()["documents"][0][0]


google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
    api_key=os.environ["GOOGLE_KEY"]
)


def gen_graph():
    retriever = ChromaRetriever(embedding_function=google_ef)

    augmenter = Augmenter()

    passages = load_c4_articles("/home/luis/c4/realnewslike", 100)
    data_ids = [f"doc_{i}" for i in range(len(passages))]
    retriever.add(documents=passages, ids=data_ids)

    # build graph
    llm = VLLM(model="meta-llama/Llama-3.2-1B-Instruct")
    retriever.query_helper = types.MethodType(query_helper, retriever)
    retrieved_results = retriever.query_helper()
    augmented_text = augmenter.format(retrieved_results)

    return llm.generate(augmented_text)


if __name__ == "__main__":
    result = gen_graph()
    rag_calling = ragoo.get_rag(result)
    import orchestration.orchestrator as orchestrator

    filename = "single_config"
    server_script = f"""export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']} && export GOOGLE_KEY={os.environ['GOOGLE_KEY']}"""
    orchestrator.run(
        rag_calling,
        config_path=f"{os.environ['WORKSPACE_DIR']}/tests/benchmarks/node_experiments/{filename}.json",
        server_script=server_script,
    )
