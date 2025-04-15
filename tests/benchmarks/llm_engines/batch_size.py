import asyncio
import sys
import os
import time
import argparse
import aiohttp
from vllm import LLM, SamplingParams

sys.path.append(os.environ["WORKSPACE_DIR"])

from data.dataloader import DataLoader
from tests.benchmarks.benchmark_utils import plot_bar_results

NUM_OF_TOKENS = 128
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

    sampling_params = SamplingParams(
        min_tokens=NUM_OF_TOKENS, max_tokens=NUM_OF_TOKENS, temperature=TEMPERATURE
    )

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
                "num_predict": NUM_OF_TOKENS,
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
            "temperature": TEMPERATURE,
        }
        async with session.post(url, json=payload) as response:
            return await response.json()

    def inference(queries):
        return asyncio.run(batch_infer(queries, fetch))

    inference(WARMUP_QUERY)
    return inference


def graph_results(batch_sizes, vllm_times, ollama_times, llama_cpp_times):
    series_list = [
        {"label": "vLLM", "values": vllm_times},
        {"label": "Ollama", "values": ollama_times},
        {"label": "Llama.cpp", "values": llama_cpp_times},
    ]
    plot_bar_results(
        x_values=batch_sizes,
        series_list=series_list,
        x_label="Batch size",
        y_label="Processing time (s)",
        filename="llm_engine_batch_size_comparison",
    )


def graph_tps(
    batch_sizes,
    vllm_batch_times,
    vllm_tokens,
    ollama_batch_times,
    ollama_tokens,
    llama_cpp_batch_times,
    llama_cpp_tokens,
):
    vllm_tps = [tokens / time for tokens, time in zip(vllm_tokens, vllm_batch_times)]
    ollama_tps = [
        tokens / time for tokens, time in zip(ollama_tokens, ollama_batch_times)
    ]
    llama_cpp_tps = [
        tokens / time for tokens, time in zip(llama_cpp_tokens, llama_cpp_batch_times)
    ]

    series_list = [
        {"label": "Ollama", "values": ollama_tps},
        {"label": "Llama.cpp", "values": llama_cpp_tps},
        {"label": "vLLM", "values": vllm_tps},
    ]

    plot_bar_results(
        x_values=batch_sizes,
        series_list=series_list,
        x_label="Batch size",
        y_label="Tokens per second",
        filename="llm_engine_batch_size_tps",
    )


def graph_qps(batch_sizes, vllm_times, ollama_times, llama_cpp_times):
    vllm_qps = [batch_size / time for batch_size, time in zip(batch_sizes, vllm_times)]
    ollama_qps = [
        batch_size / time for batch_size, time in zip(batch_sizes, ollama_times)
    ]
    llama_cpp_qps = [
        batch_size / time for batch_size, time in zip(batch_sizes, llama_cpp_times)
    ]

    series_list = [
        {"label": "vLLM", "values": vllm_qps},
        {"label": "Llama.cpp", "values": llama_cpp_qps},
        {"label": "Ollama", "values": ollama_qps},
    ]

    plot_bar_results(
        x_values=batch_sizes,
        series_list=series_list,
        x_label="Batch size",
        y_label="Queries per second",
        filename="llm_engine_batch_size_qps",
    )


def graph_per_query_latency(batch_sizes, vllm_times, ollama_times, llama_cpp_times):
    vllm_per_query_latency = [
        time / batch_size for time, batch_size in zip(vllm_times, batch_sizes)
    ]
    ollama_per_query_latency = [
        time / batch_size for time, batch_size in zip(ollama_times, batch_sizes)
    ]
    llama_cpp_per_query_latency = [
        time / batch_size for time, batch_size in zip(llama_cpp_times, batch_sizes)
    ]

    series_list = [
        {"label": "vLLM", "values": vllm_per_query_latency},
        {"label": "Llama.cpp", "values": llama_cpp_per_query_latency},
        {"label": "Ollama", "values": ollama_per_query_latency},
    ]

    plot_bar_results(
        x_values=batch_sizes,
        series_list=series_list,
        x_label="Batch size",
        y_label="Per query latency (s)",
        filename=f"llm_engine_batch_size_per_query_latency",
    )


def get_num_tokens(llm_engine, response):
    def check(eval_token_count):
        if eval_token_count != NUM_OF_TOKENS:
            raise ValueError(
                f"Expected {NUM_OF_TOKENS} tokens, but got {eval_token_count}."
            )

    token_count = 0

    if llm_engine == "vllm":
        for res in response:
            eval_token_count = len(res.outputs[0].token_ids)
            check(eval_token_count)
            token_count += eval_token_count  # + len(res.prompt_token_ids)
    elif llm_engine == "ollama":
        for res in response:
            eval_token_count = res["eval_count"]
            check(eval_token_count)
            token_count += eval_token_count  # + res["prompt_eval_count"]
    elif llm_engine == "llama_cpp":
        for res in response:
            eval_token_count = res["tokens_predicted"]
            check(eval_token_count)
            token_count += eval_token_count  # + res["tokens_evaluated"]

    return token_count


def main(batch_sizes, llm_engine):
    if llm_engine == "vllm":
        inference_fn = setup_vllm()
    elif llm_engine == "ollama":
        inference_fn = setup_ollama()
    elif llm_engine == "llama_cpp":
        inference_fn = setup_llama_cpp()
    else:
        raise ValueError("Invalid LLM engine specified.")

    queries = dataloader.get_random_batch(batch_size=sum(batch_sizes))
    batch_times = []
    batch_tokens = []
    offset = 0
    for batch_size in batch_sizes:
        curr_queries = queries[offset : offset + batch_size]
        offset += batch_size

        start_time = time.monotonic()
        response = inference_fn(curr_queries)
        end_time = time.monotonic()
        duration = end_time - start_time

        num_tokens = get_num_tokens(llm_engine, response)
        batch_tokens.append(num_tokens)
        batch_times.append(duration)
        print(f"Batch size: {batch_size}, Time taken: {duration:.2f} seconds")

    print(f"{llm_engine}_batch_times = {batch_times}")
    print(f"{llm_engine}_batch_tokens = {batch_tokens}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--llm-engine", type=str, choices=["vllm", "ollama", "llama_cpp"]
    )
    parser.add_argument("--graph", default=False)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    dataloader = Loader(
        dataset_name="sentence-transformers/eli5",
        split="train[:70000]",
        seed=42,
        trust_remote_code=True,
        default_batch=1,
    )

    batch_sizes = [1, 2, 4, 8, 16]

    if not args.graph:
        main(batch_sizes, args.llm_engine)
