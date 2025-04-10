import argparse
import asyncio
import sys, os
import types

import aiohttp

sys.path.append(os.environ["WORKSPACE_DIR"])


import ragoo
from ragoo import ChromaRetriever, Augmenter, VLLM, Generator
from data.dataloader import load_c4_articles


class AugmenterRAGOO(Augmenter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }

    def get_init_params(self):
        return self.init_params

    def get_class_path(self):
        return os.path.abspath(sys.modules[self.__module__].__file__)

    @ragoo.make
    def generate_prompt(self, passages):
        prompt = "What is your opinion on the following passages: {}".format(
            "\n\n".join(passages)
        )
        return prompt


# class LLaMaCPP(Generator):
#     def __init__(self, *args, **kwargs):
#         """
#         cd /home/luis/llama.cpp
#         CUDA_VISIBLE_DEVICES=0 ./build/bin/llama-server \
#             --model /home/luis/llama3.1-8b/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
#             -np 16 \
#             --n-gpu-layers 100 \
#             --flash-attn \
#             -n 128 \
#             -c 8192 \
#             -b 512
#         """
#         super().__init__(*args, **kwargs)
#         self.init_params = {
#             "args": args,
#             "kwargs": kwargs,
#         }
#         self.url = "http://127.0.0.1:8080/completion"

#     def get_init_params(self):
#         return self.init_params

#     def get_class_path(self):
#         return os.path.abspath(sys.modules[self.__module__].__file__)

#     @ragoo.make
#     def generate(self, query):
#         def generate_payload(query):
#             return {
#                 "model": "llama3.1:8b",
#                 "prompt": query,
#                 "max_tokens": 128,
#                 "temperature": 0.0,
#             }

#         async def fetch(session, query):
#             payload = generate_payload(query)
#             async with session.post(self.url, json=payload) as response:
#                 return await response.json()

#         async def batch_infer(queries):
#             async with aiohttp.ClientSession() as session:
#                 tasks = [fetch(session, query) for query in queries]
#                 responses = await asyncio.gather(*tasks)
#             return responses

#         if isinstance(query, str):
#             query = [query]
    
#         return asyncio.run(batch_infer(query))


current_dir = os.path.dirname(os.path.abspath(__file__))

retriever = ChromaRetriever(
    path=f"{current_dir}/chroma_db_ret", collection_name="ret"
)

docs = load_c4_articles("/home/luis/c4/realnewslike", 5_000)
retriever.add(ids=[str(i) for i in range(len(docs))], documents=docs)


@ragoo.make
def query_helper(self, query_texts):
    return (
        self.query(query_texts=query_texts, n_results=5)
        .get()["documents"][0][0]
        .replace('"', "")
        .replace("'", "")
    )


def gen_graph():
    augmenter = AugmenterRAGOO()
    # llama_cpp = LLaMaCPP(model="llama3.1:8b")
    vllm = VLLM(model="meta-llama/Llama-3.1-8B-Instruct")

    retriever.query_helper = types.MethodType(query_helper, retriever)

    # Build graph
    query = "What is the capital of Ethiopia?"

    retrieved_results = retriever.query_helper(query)
    augmented_text = augmenter.generate_prompt(retrieved_results)
    thought = vllm.generate(augmented_text)
    retrieved_results = retriever.query_helper(thought)
    return vllm.generate(retrieved_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--option", choices=["retriever", "generator", "control"], required=True)
    args = parser.parse_args()

    result = gen_graph()
    rag_calling = ragoo.get_rag(result)
    print(rag_calling)
    import orchestration.orchestrator as orchestrator

    server_script = f""". ~/miniconda3/etc/profile.d/conda.sh && conda activate ragoo && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']}"""
    orchestrator.run(
        rag_calling,
        config_path=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), f"{args.option}.json"
        ),
        server_script=server_script,
    )