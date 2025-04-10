import asyncio
import sys
import os
import time
import argparse
import aiohttp
from vllm import LLM, SamplingParams

sys.path.append(os.environ["WORKSPACE_DIR"])

from data.dataloader import DataLoader

MAX_TOKENS = 128
TEMPERATURE = 0.0
CONTEXT_LENGTH = 8192
MAX_NUM_SEQS = 16
SEED = 1
WARMUP_QUERY = ["What is the capital of France?"]


class Loader(DataLoader):
    def post_process(self, batch):
        return [b for b in batch["question"]]


def setup_vllm():
    llm = LLM(
        model="meta-llama/Llama-3.1-8B",
        max_model_len=CONTEXT_LENGTH,
        max_num_seqs=MAX_NUM_SEQS,
        seed=SEED,
    )

    sampling_params = SamplingParams(max_tokens=MAX_TOKENS, temperature=TEMPERATURE)

    def inference(queries):
        return llm.generate(
            queries,
            sampling_params=sampling_params,
        )

    inference(WARMUP_QUERY)
    return inference


async def batch_infer(queries, fetch):
    async with aiohttp.ClientSession() as session:
        tasks = [fetch(session, query) for query in queries]
        responses = await asyncio.gather(*tasks)
    return responses


def setup_ollama():
    url = "http://localhost:11501/api/generate"

    async def fetch(session, query):
        payload = {
            "model": "llama3.1:8b",
            "prompt": query,
            "stream": False,
            "options": {
                "temperature": TEMPERATURE,
                "num_predict": MAX_TOKENS,
                "num_ctx": CONTEXT_LENGTH,
                "seed": SEED,
            },
        }

        async with session.post(url, json=payload) as response:
            res = await response.json()

        return res

    def inference(queries):
        return asyncio.run(batch_infer(queries, fetch))

    inference(WARMUP_QUERY)
    return inference


def setup_llama_cpp():
    url = "http://127.0.0.1:8080/completion"

    async def fetch(session, query):
        payload = {
            "prompt": query,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
        }
        async with session.post(url, json=payload) as response:
            return await response.json()

    def inference(queries):
        return asyncio.run(batch_infer(queries, fetch))

    inference(WARMUP_QUERY)
    return inference


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--llm-engine", type=str, choices=["vllm", "ollama", "llama_cpp"]
    )
    return parser.parse_args()


def main(batch_sizes, inference_fn):
    queries = dataloader.get_random_batch(batch_size=sum(batch_sizes))
    batch_times = []
    offset = 0
    for batch_size in batch_sizes:
        curr_queries = queries[offset : offset + batch_size]
        offset += batch_size

        start_time = time.monotonic()
        response = inference_fn(curr_queries)
        end_time = time.monotonic()
        duration = end_time - start_time

        if isinstance(response, list):
            print(f"Responded with {len(response)} items.")

        batch_times.append(duration)
        print(f"Batch size: {batch_size}, Time taken: {duration:.2f} seconds")

    print("Batch sizes:", batch_sizes)
    print("Batch times:", batch_times)


if __name__ == "__main__":
    args = parse_args()
    if args.llm_engine == "vllm":
        inference_fn = setup_vllm()
    elif args.llm_engine == "ollama":
        inference_fn = setup_ollama()
    elif args.llm_engine == "llama_cpp":
        inference_fn = setup_llama_cpp()
    else:
        raise ValueError("Invalid LLM engine specified.")

    dataloader = Loader(
        dataset_name="sentence-transformers/eli5",
        split="train[:70000]",
        seed=42,
        trust_remote_code=True,
        default_batch=1,
    )

    batch_sizes = [1, 2, 4, 8, 16]
    main(batch_sizes, inference_fn)
