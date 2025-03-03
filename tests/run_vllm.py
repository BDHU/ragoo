import gzip
import json
import sys, os
import types

from vllm import SamplingParams

# from vllm.model_executor.model_loader.weight_utils import safetensors_weights_iterator
# from vllm.worker.model_runner import GPUModelRunnerBase

sys.path.append(os.environ["WORKSPACE_DIR"])

import chromadb.utils.embedding_functions as embedding_functions

import ragoo
from ragoo import ChromaRetriever, Augmenter, VLLM


# Load C4 Articles
def load_c4_articles(c4_dir, max_articles):
    articles = []
    c4_files = [
        os.path.join(c4_dir, fname)
        for fname in os.listdir(c4_dir)
        if fname.endswith(".json.gz")
    ]

    for fpath in c4_files:
        with gzip.open(fpath, mode="rt", encoding="utf-8") as fin:
            for line in fin:
                try:
                    data = json.loads(line)
                    text = data.get("text", "").strip()
                    if text:
                        articles.append(text)
                        if max_articles and len(articles) >= max_articles:
                            return articles
                except json.JSONDecodeError:
                    continue
    return articles


@ragoo.make
def query_helper(self, query, n_results=1):
    return self.query(query_texts=query, n_results=n_results).get()["documents"][0][0]

google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
    api_key=os.environ["GOOGLE_KEY"]
)

def gen_graph():
    retriever = ChromaRetriever(embedding_function=google_ef)

    augmenter = Augmenter()

    passages = [
        "The Lost Gravity was manufactured by Mack Rides.",
        "Mack Rides is a German company that manufactures roller coasters and other amusement rides.",
        "Sushi is a Japanese dish of prepared vinegared rice.",
    ]
    passages.extend(load_c4_articles("/home/luis/c4/realnewslike", 10))
    data_ids = [f"doc_{i}" for i in range(len(passages))]
    retriever.add(documents=passages, ids=data_ids)

    # build graph
    query = "In what country was Lost Gravity manufactured?"

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.95,
    )
    llm = VLLM(model="meta-llama/Llama-3.2-1B-Instruct")
    retriever.query_helper = types.MethodType(query_helper, retriever)
    retrieved_results = retriever.query_helper(query=query, n_results=1)
    template = "Here is the retrieve context: {}."
    augmented_text = augmenter.format(template, retrieved_results)

    return llm.generate(augmented_text, sampling_params, use_tqdm=False)


if __name__ == "__main__":
    result = gen_graph()
    rag_calling = ragoo.get_rag(result)

    import orchestration.orchestrator as orchestrator

    workspace_dir = os.environ["WORKSPACE_DIR"]
    server_script = f"""export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']} && export GOOGLE_KEY={os.environ['GOOGLE_KEY']}"""
    orchestrator.run(
        rag_calling,
        config_path=workspace_dir + "/tests/vllm_config.json",
        server_script=server_script,
    )
