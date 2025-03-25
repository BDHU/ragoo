import sys, os
import types

sys.path.append(os.environ["WORKSPACE_DIR"])


import ragoo
from ragoo import ChromaRetriever, Augmenter, VLLM
from data.dataloader import load_c4_articles

current_dir = os.path.dirname(os.path.abspath(__file__))

retriever1 = ChromaRetriever(path="./chroma_db_ret1", collection_name="ret1")
retriever2 = ChromaRetriever(path="chroma_db_ret2", collection_name="ret2")
retriever3 = ChromaRetriever(path="./chroma_db_ret3", collection_name="ret3")

articles = load_c4_articles("/home/luis/c4/realnewslike", 300)
data_ids = [f"doc_{i}" for i in range(len(articles))]

n = len(articles) // 3
retriever1.add(documents=articles[:n], ids=data_ids[:n])
retriever2.add(documents=articles[n : 2 * n], ids=data_ids[n : 2 * n])
retriever3.add(documents=articles[2 * n :], ids=data_ids[2 * n :])


@ragoo.make
def query_helper(self, query_texts, n_results=3):
    return (
        self.query(query_texts=query_texts, n_results=n_results)
        .get()["documents"][0][0]
        .replace('"', "")
        .replace("'", "")
    )


def gen_graph():
    augmenter = Augmenter()
    llm = VLLM(model="meta-llama/Llama-3.2-1B-Instruct")

    retriever1.query_helper = types.MethodType(query_helper, retriever1)
    retriever2.query_helper = types.MethodType(query_helper, retriever2)
    retriever3.query_helper = types.MethodType(query_helper, retriever3)

    # Build graph
    query = "What is the capital of Ethiopia?"
    retrieved_results1 = retriever1.query_helper(query)
    retrieved_results2 = retriever2.query_helper(retrieved_results1)
    retrieved_results3 = retriever3.query_helper(retrieved_results2)

    augmented_text = augmenter.format(
        retrieved_results3, "What is your opinion on the following passage: {}"
    )

    return llm.generate(augmented_text)


if __name__ == "__main__":
    result = gen_graph()
    rag_calling = ragoo.get_rag(result)
    import orchestration.orchestrator as orchestrator

    filename = "single"
    server_script = f""". ~/miniconda3/etc/profile.d/conda.sh && conda activate ragoo && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']}"""
    orchestrator.run(
        rag_calling,
        config_path=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), f"{filename}.json"
        ),
        server_script=server_script,
    )
