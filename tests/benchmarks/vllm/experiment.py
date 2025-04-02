import argparse
import sys
import os
import torch
import csv


sys.path.append(os.environ["WORKSPACE_DIR"])

from tests.benchmarks import benchmark_utils
from vllm import LLM, SamplingParams, RequestOutput


# Utils
def get_sampling_params(output_token_count):
    return SamplingParams(
        best_of=1,
        temperature=0.0,
        top_k=1,
        seed=42,
        min_tokens=output_token_count,
        max_tokens=output_token_count,
    )


def batch_metrics(b_outputs: list[RequestOutput]):
    arrival_time = b_outputs[0].metrics.arrival_time
    first_token_time = b_outputs[0].metrics.first_token_time
    finished_time = b_outputs[-1].metrics.finished_time

    total_tokens = 0
    for b_output in b_outputs:
        total_tokens += len(b_output.outputs[0].token_ids)
        metrics = b_output.metrics
        if metrics.arrival_time < arrival_time:
            raise Exception("[BATCH]: Found arrival time smaller than [0] index")
        if metrics.finished_time > finished_time:
            raise Exception("[BATCH]: Found finished_time time greater than [-1] index")

    ttft = first_token_time - arrival_time
    tpot = (finished_time - first_token_time) / (total_tokens - 1)
    print(
        f"[BATCH]: Based on our TTFT and TPOT we expect a latency of {(ttft + tpot * (total_tokens - 1)):.2f} seconds"
    )
    return ttft, tpot, finished_time - arrival_time


def seq_metrics(
    seq_outputs: list[list[RequestOutput]],
):  # Each inner list is of length 1
    arrival_time = seq_outputs[0][0].metrics.arrival_time
    first_token_time = seq_outputs[0][0].metrics.first_token_time
    finished_time = seq_outputs[-1][0].metrics.finished_time

    def extract_ttft(output: RequestOutput):
        metrics = output.metrics
        if metrics.arrival_time < arrival_time:
            raise Exception("[SEQ]: Found arrival time smaller than [0] index")
        if metrics.first_token_time < first_token_time:
            raise Exception("[SEQ]: Found first token time smaller than [0] index")
        if metrics.finished_time > finished_time:
            raise Exception("[SEQ]: Found finished time greater than [-1] index")

        ttft = metrics.first_token_time - arrival_time
        return ttft, len(output.outputs[0].token_ids)

    results = [extract_ttft(output[0]) for output in seq_outputs]
    batch_size = len(seq_outputs)
    total_ttft, total_tokens = map(sum, zip(*results))
    avg_ttft = total_ttft / batch_size
    tpot = (finished_time - first_token_time) / (total_tokens - 1)

    print(
        f"[SEQ]: Based on our TTFT and TPOT we expect a latency of {(avg_ttft + tpot * (total_tokens - 1)):.2f} seconds"
    )

    return (
        avg_ttft,
        tpot,
        finished_time - arrival_time,
    )  # Average TTFT, Average TPOT, Latency


@benchmark_utils.timer_decorator
def batched_gen(llm: LLM, prompts, sampling_params):
    return llm.generate(prompts, sampling_params, use_tqdm=False)


@benchmark_utils.timer_decorator
def seq_gen(llm: LLM, prompts, sampling_params):
    return [llm.generate(prompt, sampling_params, use_tqdm=False) for prompt in prompts]


# Batching Experiment


def batch_experiment(min_batch, max_batch, output_token_count, c4_dir):
    llm = LLM(model="meta-llama/Llama-3.2-1B-Instruct")
    sampling_params = get_sampling_params(output_token_count=output_token_count)

    seq_tpots, b_tpots = [], []
    seq_ttfts, b_ttfts = [], []
    seq_latencies, b_latencies = [], []

    batch_sizes = []
    current_batch = min_batch
    while current_batch <= max_batch:
        batch_sizes.append(current_batch)
        current_batch *= 2

    prompts = benchmark_utils.load_c4_articles(c4_dir, max_articles=sum(batch_sizes))

    offset = 0
    for batch_size in batch_sizes:
        print(f"--- Running for batch size: {batch_size} ---")
        prompt_subset = prompts[offset : offset + batch_size]

        # Batched processing.
        torch.cuda.empty_cache()
        b_elapsed, b_outputs = batched_gen(llm, prompt_subset, sampling_params)
        b_ttft, b_tpot, b_latency = batch_metrics(b_outputs=b_outputs)
        print(
            f"[BATCH]: Sanity Check - vLLM recorded latency = {b_latency:.2f} seconds; manually measured latency = {b_elapsed:.2f} seconds"
        )
        b_latencies.append(b_latency)
        b_tpots.append(b_tpot)
        b_ttfts.append(b_ttft)

        # Sequential processing.
        torch.cuda.empty_cache()
        seq_elapsed, seq_outputs = seq_gen(llm, prompt_subset, sampling_params)
        seq_ttft, seq_tpot, seq_latency = seq_metrics(seq_outputs=seq_outputs)
        print(
            f"[SEQ]: Sanity Check - vLLM recorded latency = {seq_latency:.2f} seconds; manually measured latency = {seq_elapsed:.2f} seconds"
        )
        seq_latencies.append(seq_latency)
        seq_tpots.append(seq_tpot)
        seq_ttfts.append(seq_ttft)

        offset += batch_size

    benchmark_utils.plot_bar_results(
        x_values=batch_sizes,
        series_list=[
            {"label": "Sequential Processing", "values": seq_latencies},
            {"label": "Batched Processing", "values": b_latencies},
        ],
        x_label="Batch Size",
        y_label="Processing Time (seconds)",
        filename="vllm_processing_time",
    )

    benchmark_utils.plot_line_results(
        x_values=batch_sizes,
        series_list=[
            {"label": "Sequential Processing", "values": seq_ttfts},
            {"label": "Batched Processing", "values": b_ttfts},
        ],
        x_label="Batch Size",
        y_label="TTFT (seconds)",
        filename="vllm_ttft",
    )

    benchmark_utils.plot_line_results(
        x_values=batch_sizes,
        series_list=[
            {"label": "Sequential Processing", "values": seq_tpots},
            {"label": "Batched Processing", "values": b_tpots},
        ],
        x_label="Batch Size",
        y_label="Time (s)",
        filename="vllm_tpot",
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
    sampling_params = get_sampling_params(output_token_count=output_token_count)
    prompts = [
        adjust_prompt_length(llm, article, context_length - output_token_count)
        for article in articles
    ]

    # Sequential processing.
    torch.cuda.empty_cache()
    seq_elapsed, seq_outputs = seq_gen(llm, prompts, sampling_params)
    seq_ttft, seq_tpot, seq_latency = seq_metrics(seq_outputs=seq_outputs)
    print(
        f"[SEQ] Sanity Check: vLLM recorded latency = {seq_latency:.2f} seconds; manually measured latency = {seq_elapsed:.2f} seconds"
    )

    # Batched processing.
    torch.cuda.empty_cache()
    b_elapsed, b_outputs = batched_gen(llm, prompts, sampling_params)
    b_ttft, b_tpot, b_latency = batch_metrics(b_outputs=b_outputs)
    print(
        f"[BATCH] Sanity Check: vLLM recorded latency = {b_latency:.2f} seconds; manually measured latency = {b_elapsed:.2f} seconds"
    )

    file_exists = os.path.isfile(dump_file)
    with open(dump_file, "a", newline="") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=[
                "context_length",
                "output_token_count",
                "seq_avg_ttft",
                "seq_tpot",
                "seq_latency",
                "batched_ttft",
                "batched_tpot",
                "batched_latency",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "context_length": context_length,
                "output_token_count": output_token_count,
                "seq_avg_ttft": seq_ttft,
                "seq_tpot": seq_tpot,
                "seq_latency": seq_latency,
                "batched_ttft": b_ttft,
                "batched_tpot": b_tpot,
                "batched_latency": b_latency,
            }
        )
    print(f"Results appended to {dump_file}")


# Runner


def parse_args():
    parser = argparse.ArgumentParser(description="vLLM Benchmark script")
    parser.add_argument(
        "--type",
        type=str,
        help="Which experiment to run: batching or context_length",
        choices=["batching", "context_length"],
        default="batching",
    )
    parser.add_argument(
        "--c4-dir",
        type=str,
        default="/home/luis/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )
    # Batching parameters
    parser.add_argument("--min-batch", type=int, default=1)
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument(
        "--output-token-count",
        type=int,
        default=1024,
    )
    # Context length parameters (for single-run context length experiment)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--num-articles", type=int, default=20)
    parser.add_argument(
        "--output-token-counts", type=int, nargs="+", default=[128, 1024]
    )
    parser.add_argument(
        "--dump-file",
        type=str,
        default="context_length_results.csv",
        help="CSV file to dump context length experiment results.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    if args.type == "batching":
        batch_experiment(
            args.min_batch,
            args.max_batch,
            args.output_token_count,
            args.c4_dir,
        )
    elif args.type == "context_length":
        context_len = args.context_length
        c4_articles = benchmark_utils.load_c4_articles(
            args.c4_dir, max_articles=args.num_articles
        )
        llm = LLM(
            model="meta-llama/Llama-3.2-1B-Instruct",
            max_model_len=context_len,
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
