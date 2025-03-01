import argparse
import sys
import os
import torch
import time
import matplotlib.pyplot as plt
import json
import gzip
import random

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import VLLM

# Utils


def timer_decorator(func):
    """Wraps a function call with a timer and returns (elapsed_time, result)."""

    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        return end_time - start_time, result

    return wrapper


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
    tpot = (
        (finished_time - first_token_time) / (num_tokens - 1) if num_tokens > 1 else 0.0
    )
    return ttft, tpot


def warmup(llm):
    print("Warming up the model...")
    dummy_prompt = "This is a warm-up prompt to initialize everything."
    _ = llm.generate(dummy_prompt).get()  # Single prompt
    _ = llm.generate([dummy_prompt, dummy_prompt]).get()  # Small batch


@timer_decorator
def single_gen(llm, prompt):
    return llm.generate(prompt).get()


def plot_results(
    x_values,
    series_list,
    title,
    x_label,
    y_label,
    filename,
    figsize=(8, 5),
):
    plt.figure(figsize=figsize)
    for series in series_list:
        plt.plot(
            x_values, series["values"], marker="o", linestyle="-", label=series["label"]
        )

    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.show()


# Batching Experiment


def batch_experiment(llm, steps, queries, batch_incr=10):
    warmup(llm)

    @timer_decorator
    def non_batched_query(prompts):
        """Times the total generation of prompts one by one."""
        outputs = []
        for prompt in prompts:
            outputs.append(llm.generate(prompt).get())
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
        nb_query_time, nb_outputs = non_batched_query(prompt_subset)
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

        print(
            f"Non-batched: Query time = {nb_query_time:.4f}s, Throughput = {nb_tp:.2f} prompts/s"
        )
        print(
            f"Batched: Query time = {b_query_time:.4f}s, Throughput = {b_tp:.2f} prompts/s"
        )

    plot_results(
        x_values=limits,
        series_list=[
            {"label": "Non-Batched", "values": non_batched_throughput},
            {"label": "Batched", "values": batched_throughput},
        ],
        title="Throughput Comparison (Non-batched vs Batched)",
        x_label="Number of Queries",
        y_label="Queries Per Second",
        filename="throughput_comparison.png",
    )

    plot_results(
        x_values=limits,
        series_list=[
            {"label": "Non-Batched", "values": non_batched_ttft},
            {"label": "Batched", "values": batched_ttft},
        ],
        title="TTFT Comparison (Non-batched vs Batched)",
        x_label="Number of Queries",
        y_label="Time (seconds)",
        filename="ttft_comparison.png",
    )

    plot_results(
        x_values=limits,
        series_list=[
            {"label": "Non-Batched", "values": non_batched_tpot},
            {"label": "Batched", "values": batched_tpot},
        ],
        title="TPOT Comparison (Non-batched vs Batched)",
        x_label="Number of Queries",
        y_label="Time (s/token)",
        filename="tpot_comparison.png",
    )


# Context Length Experiment


def load_c4_lines(c4_dir, max_lines=2000):
    c4_files = [
        os.path.join(c4_dir, f) for f in os.listdir(c4_dir) if f.endswith(".json.gz")
    ]

    lines = []
    for fpath in c4_files:
        with gzip.open(fpath, "rt", encoding="utf-8") as fin:
            for line in fin:
                if len(lines) >= max_lines:
                    break
                data = json.loads(line)
                text = data.get("text", "")
                if text.strip():
                    lines.append(text.strip())
        if len(lines) >= max_lines:
            break
    return lines


def truncate_prompt(llm, text, max_tokens):
    """
    Tokenizes `text` and truncates it to `max_tokens`.
    Then detokenizes. This ensures we respect actual token counts.
    """
    tokenizer = llm.get_tokenizer()
    token_ids = tokenizer.encode_tokens(text)
    trunc_ids = token_ids[:max_tokens]
    return tokenizer.decode_tokens(trunc_ids)


def context_length_experiment(
    llm,
    lines,
    min_context_length,
    max_context_length,
    step,
    num_prompts,
):
    warmup(llm)

    context_lengths = range(min_context_length, max_context_length + 1, step)
    avg_ttft_values = []
    avg_tpot_values = []

    for context_len in context_lengths:
        total_ttft = 0.0
        total_tpot = 0.0

        # Randomly sample lines from loaded C4 data
        sampled_lines = random.sample(lines, min(num_prompts, len(lines)))

        for text_line in sampled_lines:
            truncated_prompt = truncate_prompt(llm, text_line, context_len)
            elapsed, output = single_gen(llm, truncated_prompt)
            # output is typically a list with one RequestOutput
            ttft, tpot = extract_metrics(output[0])
            total_ttft += ttft
            total_tpot += tpot

        avg_ttft = total_ttft / num_prompts
        avg_tpot = total_tpot / num_prompts

        print(
            f"Context Len={context_len}: avg TTFT={avg_ttft:.4f}s, avg TPOT={avg_tpot:.4f}s"
        )
        avg_ttft_values.append(avg_ttft)
        avg_tpot_values.append(avg_tpot)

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

    parser.add_argument(
        "--c4_dir",
        type=str,
        default="/home/luis/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )

    parser.add_argument(
        "--max_c4_lines",
        type=int,
        default=2000,
        help="Maximum number of lines to load from C4 dataset.",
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

    # Context length parameters
    parser.add_argument(
        "--min_context_length",
        type=int,
        default=128,
        help="Minimum context length to test in the experiment.",
    )
    parser.add_argument(
        "--max_context_length",
        type=int,
        default=2048,
        help="Maximum context length to test in the experiment.",
    )
    parser.add_argument(
        "--context_step",
        type=int,
        default=256,
        help="Step size for the context length sweep.",
    )
    parser.add_argument(
        "--context_num_prompts",
        type=int,
        default=8,
        help="How many random prompts to test at each context length.",
    )

    args = parser.parse_args()

    llm = VLLM(model="meta-llama/Llama-3.2-1B-Instruct")

    c4_lines = load_c4_lines(args.c4_dir, max_lines=args.max_c4_lines)
    if not c4_lines:
        print(f"Could not load any lines from {args.c4_dir}. Aborting.")
        return

    if args.type == "batching":
        if len(c4_lines) < args.steps:
            print(
                f"Warning: requested up to {args.steps} lines, but only {len(c4_lines)} loaded."
            )
        batch_experiment(
            llm=llm,
            steps=args.steps,
            queries=c4_lines,
            batch_incr=args.batch_incr,
        )

    elif args.type == "context_length":
        context_length_experiment(
            llm=llm,
            lines=c4_lines,
            min_context_length=args.min_context_length,
            max_context_length=args.max_context_length,
            step=args.context_step,
            num_prompts=args.context_num_prompts,
        )


if __name__ == "__main__":
    main()
