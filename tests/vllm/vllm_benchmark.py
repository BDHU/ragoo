import argparse
import gc
import sys
import os
import torch
import json
import gzip
import random
import csv

from vllm import SamplingParams

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo, tests
from ragoo import VLLM
from tests.benchmark_utils import timer_decorator, plot_results


# Utils

sampling_params = SamplingParams(best_of=1, temperature=0.0, top_k=1, seed=42)



def extract_metrics(output):
    """
    TTFT = first_token_time - arrival_time
    TPOT = (finished_time - first_token_time) / (num_tokens - 1),
           if more than one token generated.
    """
    metrics = output.metrics
    arrival_time = metrics.arrival_time
    first_token_time = metrics.first_token_time
    finished_time = metrics.finished_time
    token_ids = output.outputs[0].token_ids

    ttft = first_token_time - arrival_time
    num_tokens = len(token_ids)
    tpot = ((finished_time - first_token_time) / (num_tokens - 1)
            if num_tokens > 1 else 0.0)
    return ttft, tpot

@timer_decorator
def single_gen(llm: VLLM, prompt):
    return llm.generate(prompt, sampling_params).get()


def truncate_prompt(llm: VLLM, text, max_tokens):
    tokenizer = llm.llm.get_tokenizer()
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    trunc_ids = token_ids[:(max_tokens - 1)]
    return tokenizer.decode(trunc_ids)

# Batching Experiment

def batch_experiment(steps, queries, batch_incr=10):
    llm = VLLM(model="meta-llama/Llama-3.2-1B-Instruct")

    @timer_decorator
    def non_batched_query(llm: VLLM, prompts):
        outputs = []
        for prompt in prompts:
            result = llm.generate(prompt, sampling_params).get()
            outputs.append(result)
        return outputs

    non_batched_ttft = []
    non_batched_tpot = []
    batched_ttft = []
    batched_tpot = []
    non_batched_throughput = []
    batched_throughput = []

    limits = list(range(batch_incr, steps + 1, batch_incr))

    for limit in limits:
        print(f"\n--- Running generation for limit: {limit} ---")
        prompt_subset = queries[:limit]

        # Non-batched
        torch.cuda.empty_cache()
        nb_query_time, nb_outputs = non_batched_query(llm, prompt_subset)
        nb_ttft = 0.0
        nb_tpot = 0.0
        for out in nb_outputs:
            ttft, tpot = extract_metrics(out[0])
            nb_ttft += ttft
            nb_tpot += tpot
        nb_ttft /= len(nb_outputs)
        nb_tpot /= len(nb_outputs)

        # Batched
        torch.cuda.empty_cache()
        b_query_time, b_outputs = single_gen(llm, prompt_subset)
        b_ttft = 0.0
        b_tpot = 0.0
        for out in b_outputs:
            ttft, tpot = extract_metrics(out)
            b_ttft += ttft
            b_tpot += tpot
        b_ttft /= len(b_outputs)
        b_tpot /= len(b_outputs)

        non_batched_ttft.append(nb_ttft)
        non_batched_tpot.append(nb_tpot)
        batched_ttft.append(b_ttft)
        batched_tpot.append(b_tpot)

        print(f"Non-batched: TTFT = {nb_ttft:.4f}s, TPOT = {nb_tpot:.4f}s")
        print(f"Batched: TTFT = {b_ttft:.4f}s, TPOT = {b_tpot:.4f}s")

        nb_tp = limit / nb_query_time if nb_query_time > 0 else 0.0
        b_tp = limit / b_query_time if b_query_time > 0 else 0.0

        non_batched_throughput.append(nb_tp)
        batched_throughput.append(b_tp)

        print(f"Non-batched: Query time = {nb_query_time:.4f}s, Throughput = {nb_tp:.2f} prompts/s")
        print(f"Batched: Query time = {b_query_time:.4f}s, Throughput = {b_tp:.2f} prompts/s")

    plot_results(
        x_values=limits,
        series_list=[
            {"label": "Non-Batched", "values": non_batched_throughput},
            {"label": "Batched", "values": batched_throughput},
        ],
        title="vLLM Throughput Comparison (Non-batched vs Batched)",
        x_label="Number of Queries",
        y_label="Queries Per Second",
        filename="vllm_batch_throughput_comparison.png",
    )

    plot_results(
        x_values=limits,
        series_list=[
            {"label": "Non-Batched", "values": non_batched_ttft},
            {"label": "Batched", "values": batched_ttft},
        ],
        title="vLLM TTFT Comparison (Non-batched vs Batched)",
        x_label="Number of Queries",
        y_label="Time (seconds)",
        filename="vllm_batch_ttft_comparison.png",
    )

    plot_results(
        x_values=limits,
        series_list=[
            {"label": "Non-Batched", "values": non_batched_tpot},
            {"label": "Batched", "values": batched_tpot},
        ],
        title="vLLM TPOT Comparison (Non-batched vs Batched)",
        x_label="Number of Queries",
        y_label="Time (s/token)",
        filename="vllm_batch_tpot_comparison.png",
    )

# Context Length Experiment (Single Context Length Dump)

def run_context_length_dump(articles, context_length, num_prompts, dump_file="context_length_results.csv"):
    """
    Runs the experiment for a single context length and dumps the metrics to a CSV file.
    Metrics: TTFT (time-to-first-token), TPOT (time-per-token), and total service time.
    """
    torch.cuda.empty_cache()
    gc.collect()

    llm = VLLM(
        model="meta-llama/Llama-3.2-1B-Instruct",
        max_model_len=context_length,
        max_num_seqs=1
    )

    total_ttft = 0.0
    total_tpot = 0.0
    total_service_time = 0.0

    sampled_articles = random.sample(articles, min(num_prompts, len(articles)))

    for article in sampled_articles:
        prompt = truncate_prompt(llm, article, context_length)
        elapsed, output = single_gen(llm, prompt)
        ttft, tpot = extract_metrics(output[0])
        total_ttft += ttft
        total_tpot += tpot
        total_service_time += elapsed

    avg_ttft = total_ttft / num_prompts
    avg_tpot = total_tpot / num_prompts
    throughput = num_prompts / total_service_time

    print(f"Context Length={context_length}: avg TTFT={avg_ttft:.4f}s, avg TPOT={avg_tpot:.4f}s, throughput={throughput:.4f}s")

    file_exists = os.path.isfile(dump_file)
    with open(dump_file, "a", newline="") as csvfile:
        fieldnames = ["context_length", "avg_ttft", "avg_tpot", "throughput"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "context_length": context_length,
            "avg_ttft": avg_ttft,
            "avg_tpot": avg_tpot,
            "throughput": throughput
        })
    print(f"Results appended to {dump_file}")

# Graph Mode: Read the dumped file and plot graphs for context length experiment

def graph_context_length_results(dump_file="context_length_results.csv"):
    context_lengths = []
    avg_ttft_values = []
    avg_tpot_values = []
    throughput = []
    
    with open(dump_file, "r") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            context_lengths.append(int(row["context_length"]))
            avg_ttft_values.append(float(row["avg_ttft"]))
            avg_tpot_values.append(float(row["avg_tpot"]))
            throughput.append(float(row["throughput"]))
    
    plot_results(
        x_values=context_lengths,
        series_list=[{"label": "TTFT", "values": avg_ttft_values}],
        title="TTFT vs. Context Length",
        x_label="Context Length (tokens)",
        y_label="TTFT (s)",
        filename="context_length_ttft.png",
    )

    plot_results(
        x_values=context_lengths,
        series_list=[{"label": "TPOT", "values": avg_tpot_values}],
        title="TPOT vs. Context Length",
        x_label="Context Length (tokens)",
        y_label="TPOT (s/token)",
        filename="context_length_tpot.png",
    )

    plot_results(
        x_values=context_lengths,
        series_list=[{"label": "Total Time", "values": throughput}],
        title="Throughput vs. Context Length",
        x_label="Context Length (tokens)",
        y_label="Queries per Second",
        filename="context_length_throughput.png",
    )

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

# Runner

def main():
    parser = argparse.ArgumentParser(description="vLLM Benchmark script")
    parser.add_argument(
        "--type",
        type=str,
        help="Which experiment to run: batching, context_length, or graph",
        choices=["batching", "context_length", "graph"],
        default="batching",
    )
    parser.add_argument(
        "--c4_dir",
        type=str,
        default="/home/luis/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )
    parser.add_argument(
        "--max_c4_articles",
        type=int,
        default=2000,
        help="Maximum number of articles to load from C4 dataset.",
    )
    # Batching parameters
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Maximum total number of prompts that will be batched at once.",
    )
    parser.add_argument(
        "--batch_incr",
        type=int,
        default=10,
        help="Increment for the batch size sweep (default=10).",
    )
    # Context length parameters (for single-run context length experiment)
    parser.add_argument(
        "--context_length",
        type=int,
        default=1024,
        help="Context length to test in the experiment (for context_length mode).",
    )
    parser.add_argument(
        "--context_num_prompts",
        type=int,
        default=1000,
        help="How many random prompts to test for context_length mode.",
    )
    # Dump file for context_length experiment
    parser.add_argument(
        "--dump_file",
        type=str,
        default="context_length_results.csv",
        help="CSV file to dump context length experiment results.",
    )

    args = parser.parse_args()
    c4_articles = load_c4_articles(args.c4_dir, max_articles=args.max_c4_articles)
    if not c4_articles:
        print(f"Could not load any articles from {args.c4_dir}. Aborting.")
        return

    if args.type == "batching":
        if len(c4_articles) < args.steps:
            print(f"Warning: requested up to {args.steps} articles, but only {len(c4_articles)} loaded.")
        batch_experiment(
            steps=args.steps,
            queries=c4_articles,
            batch_incr=args.batch_incr,
        )
    elif args.type == "context_length":
        run_context_length_dump(
            articles=c4_articles,
            context_length=args.context_length,
            num_prompts=args.context_num_prompts,
            dump_file=args.dump_file,
        )
    elif args.type == "graph":
        graph_context_length_results(dump_file=args.dump_file)

if __name__ == "__main__":
    main()
