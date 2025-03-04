import argparse
import sys
import os
import torch
import csv

from vllm import SamplingParams, RequestOutput

sys.path.append(os.environ["WORKSPACE_DIR"])

import tests
from vllm import LLM
from tests.benchmarks import benchmark_utils


# Utils


def extract_metrics(output: RequestOutput):
    """
    TTFT = first_token_time - arrival_time
    TPOT = (finished_time - first_token_time) / (num_tokens - 1),
    """
    metrics = output.metrics
    arrival_time = metrics.arrival_time
    first_token_time = metrics.first_token_time
    finished_time = metrics.finished_time
    num_tokens = len(output.outputs[0].token_ids) 
    print("Num tokens", num_tokens)
    ttft = first_token_time - arrival_time
    tpot = (finished_time - first_token_time) / (num_tokens - 1)
    return ttft, tpot


@benchmark_utils.timer_decorator
def timed_gen(llm: LLM, prompts, sampling_params):
    return llm.generate(prompts, sampling_params, use_tqdm=False)


# Batching Experiment


def batch_experiment(min_batch, max_batch, prompts, output_token_count):
    llm = LLM(model="meta-llama/Llama-3.2-1B-Instruct")
    sampling_params = SamplingParams(
        best_of=1,
        temperature=0.0,
        top_k=1,
        seed=42,
        min_tokens=output_token_count,
        max_tokens=output_token_count,
    )

    @benchmark_utils.timer_decorator
    def sequential_queries(prompts):
        return [
            llm.generate(prompt, sampling_params, use_tqdm=False) for prompt in prompts
        ]

    seq_tpots, b_tpots = [], []
    seq_ttfts, b_ttfts = [], []
    seq_query_times, b_query_times = [], []

    batch_sizes = []
    current_batch = min_batch
    while current_batch <= max_batch:
        batch_sizes.append(current_batch)
        current_batch *= 2

    for batch_size in batch_sizes:
        print(f"--- Running for batch size: {batch_size} ---")
        prompt_subset = prompts[:batch_size]

        # Sequential processing.
        torch.cuda.empty_cache()
        seq_query_time, seq_outputs = sequential_queries(prompt_subset)
        total_ttft, total_tpot = 0.0, 0.0
        for out in seq_outputs:
            ttft, tpot = extract_metrics(out[0])
            total_ttft += ttft
            total_tpot += tpot

        # Batched processing.
        torch.cuda.empty_cache()
        b_query_time, b_outputs = timed_gen(llm, prompt_subset, sampling_params)

        min_arrival_time = float("inf")
        max_finish_time = float("-inf")
        total_tokens = 0
        first_token_time = b_outputs[0].metrics.first_token_time

        for b_output in b_outputs:
            metrics = b_output.metrics
            min_arrival_time = min(min_arrival_time, metrics.arrival_time)
            max_finish_time = max(max_finish_time, metrics.finished_time)
            total_tokens += len(b_output.outputs[0].token_ids)

        seq_ttfts.append(total_ttft / batch_size)
        b_ttfts.append(first_token_time - min_arrival_time)
        seq_tpots.append(total_tpot / batch_size)
        b_tpots.append((max_finish_time - first_token_time) / (total_tokens - 1))
        seq_query_times.append(seq_query_time)
        b_query_times.append(b_query_time)

    folder = "batch_benchmark_plots"
    os.makedirs(folder, exist_ok=True)

    benchmark_utils.plot_bar_results(
        x_values=batch_sizes,
        series_list=[
            {"label": "Sequential", "values": seq_query_times},
            {"label": "Batched", "values": b_query_times},
        ],
        title="Query Time: Sequential vs. Batch (vLLM)",
        x_label="Number of Prompts",
        y_label="Time (seconds)",
        filename=os.path.join(folder, "query_time_seq_batch_vllm.png"),
    )

    benchmark_utils.plot_line_results(
        x_values=batch_sizes,
        series_list=[
            {"label": "Sequential", "values": seq_ttfts},
            {"label": "Batched", "values": b_ttfts},
        ],
        title="TTFT: Sequential vs. Batch (vLLM)",
        x_label="Number of Prompts",
        y_label="Time (seconds)",
        filename=os.path.join(folder, "ttft_seq_batch_vllm.png"),
    )

    benchmark_utils.plot_line_results(
        x_values=batch_sizes,
        series_list=[
            {"label": "Non-Batched", "values": seq_tpots},
            {"label": "Batched", "values": b_tpots},
        ],
        title="TPOT: Sequential vs. Batch (vLLM)",
        x_label="Number of Prompts",
        y_label="Time (seconds)",
        filename=os.path.join(folder, "tpot_seq_batch_vllm.png"),
    )


# Context Length Experiment


def adjust_prompt_length(llm: LLM, prompt: str, target_token_count: int) -> str:
    tokenizer = llm.get_tokenizer()
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    additional_tokens = token_ids * ((target_token_count // len(token_ids)) + 1)
    token_ids = additional_tokens[:target_token_count]
    return tokenizer.decode(token_ids)


def run_context_length_dump(
    llm,
    articles,
    output_token_count,
    context_length,
    dump_file,
):
    sampling_params = SamplingParams(
        best_of=1,
        temperature=0.0,
        top_k=1,
        seed=42,
        min_tokens=output_token_count,
        max_tokens=output_token_count,
    )

    total_ttft = total_tpot = total_service_time = 0.0

    for article in articles:
        prompt = adjust_prompt_length(llm, article, context_length - output_token_count)
        elapsed, output = timed_gen(llm, prompt, sampling_params)
        ttft, tpot = extract_metrics(output[0])
        total_ttft += ttft
        total_tpot += tpot
        total_service_time += elapsed

    file_exists = os.path.isfile(dump_file)
    with open(dump_file, "a", newline="") as csvfile:
        fieldnames = ["context_length", "output_token_count", "avg_ttft", "avg_tpot", "total_service_time"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        num_articles = len(articles)
        writer.writerow(
            {
                "context_length": context_length,
                "output_token_count": output_token_count,
                "avg_ttft": total_ttft / num_articles,
                "avg_tpot": total_tpot / num_articles,
                "total_service_time": total_service_time,
            }
        )
    print(f"Results appended to {dump_file}")


# Runner


def main():
    parser = argparse.ArgumentParser(description="vLLM Benchmark script")
    parser.add_argument(
        "--type",
        type=str,
        help="Which experiment to run: batching or context_length",
        choices=["batching", "context_length"],
        default="batching",
    )
    # Batching parameters
    parser.add_argument("--min_batch", type=int, default=1)
    parser.add_argument("--max_batch", type=int, default=64)
    parser.add_argument(
        "--output_token_count",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--c4_dir",
        type=str,
        default="/home/luis/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )
    # Context length parameters (for single-run context length experiment)
    parser.add_argument("--context_length", type=int, default=None)
    parser.add_argument("--num_articles", type=int, default=20)
    parser.add_argument(
        "--output_token_counts", type=int, nargs="+", default=[128, 1024]
    )
    parser.add_argument(
        "--dump_file",
        type=str,
        default="context_length_results.csv",
        help="CSV file to dump context length experiment results.",
    )

    args = parser.parse_args()
    if args.type == "batching":
        max_batch = args.max_batch
        c4_articles = benchmark_utils.load_c4_articles(
            args.c4_dir, max_articles=max_batch
        )
        batch_experiment(
            min_batch=args.min_batch,
            max_batch=max_batch,
            prompts=c4_articles,
            output_token_count=args.output_token_count,
        )
    elif args.type == "context_length":
        context_len = args.context_length
        c4_articles = benchmark_utils.load_c4_articles(
            args.c4_dir, max_articles=args.num_articles
        )
        llm = LLM(
            model="meta-llama/Llama-3.2-1B-Instruct",
            max_model_len=context_len,
            max_num_seqs=1,
        )
        for output_token_count in args.output_token_counts:
            torch.cuda.empty_cache()
            run_context_length_dump(
                llm=llm,
                articles=c4_articles,
                output_token_count=output_token_count,
                context_length=context_len,
                dump_file=args.dump_file,
            )


if __name__ == "__main__":
    main()
