import subprocess
import argparse
import sys
import os
import csv
from collections import defaultdict

sys.path.append(os.environ["WORKSPACE_DIR"])

import tests
from tests.benchmarks import benchmark_utils


def run(context_len, num_articles, output_token_counts, dump_file):
    print(f"--- Running for context length: {context_len} ---")

    process = subprocess.run(
        [
            "python3",
            "vllm_benchmark.py",
            "--type",
            "context_length",
            "--context_length",
            str(context_len),
            "--num_articles",
            str(num_articles),
            "--dump_file",
            dump_file,
            "--output_token_counts",
        ]
        + list(map(str, output_token_counts)),
        stdout=sys.stdout,
        stderr=sys.stderr,
        text=True,
    )

    if process.returncode != 0:
        raise RuntimeError(
            f"Error occurred with context_len={context_len}: {process.stderr}"
        )


def graph_context_length_results(folder, dump_file):
    data = {}
    with open(dump_file, "r") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            context_length = int(row["context_length"])
            output_token_count = int(row["output_token_count"])
            if context_length not in data:
                data[context_length] = {
                    "seq_avg_ttft": {},
                    "seq_tpot": {},
                    "seq_latency": {},
                    "batched_ttft": {},
                    "batched_tpot": {},
                    "batched_latency": {},
                }
            data[context_length]["seq_avg_ttft"][output_token_count] = float(
                row["seq_avg_ttft"]
            )
            data[context_length]["seq_tpot"][output_token_count] = float(
                row["seq_tpot"]
            )
            data[context_length]["seq_latency"][output_token_count] = float(
                row["seq_latency"]
            )
            data[context_length]["batched_ttft"][output_token_count] = float(
                row["batched_ttft"]
            )
            data[context_length]["batched_tpot"][output_token_count] = float(
                row["batched_tpot"]
            )
            data[context_length]["batched_latency"][output_token_count] = float(
                row["batched_latency"]
            )

    context_lengths = sorted(data.keys())

    seq_output_tokens = set()
    batched_output_tokens = set()
    for cl in data:
        seq_output_tokens.update(data[cl]["seq_avg_ttft"].keys())
        batched_output_tokens.update(data[cl]["batched_ttft"].keys())
    seq_output_tokens = sorted(seq_output_tokens)
    batched_output_tokens = sorted(batched_output_tokens)

    ttft_series = []
    for otc in seq_output_tokens:
        ttft_series.append(
            {
                "label": f"TTFT (Sequential, Output Tokens: {otc})",
                "values": [
                    data[cl]["seq_avg_ttft"].get(otc, None) for cl in context_lengths
                ],
            }
        )
    for otc in batched_output_tokens:
        ttft_series.append(
            {
                "label": f"TTFT (Batched, Output Tokens: {otc})",
                "values": [
                    data[cl]["batched_ttft"].get(otc, None) for cl in context_lengths
                ],
            }
        )
    benchmark_utils.plot_line_results(
        x_values=context_lengths,
        series_list=ttft_series,
        title="TTFT: Context Length (vLLM)",
        x_label="Context Length (tokens)",
        y_label="Time (seconds)",
        filename=os.path.join(folder, "ttft_context_len_vllm.png"),
    )

    tpot_series = []
    for otc in seq_output_tokens:
        tpot_series.append(
            {
                "label": f"TPOT (Sequential, Output Tokens: {otc})",
                "values": [
                    data[cl]["seq_tpot"].get(otc, None) for cl in context_lengths
                ],
            }
        )
    for otc in batched_output_tokens:
        tpot_series.append(
            {
                "label": f"TPOT (Batched, Output Tokens: {otc})",
                "values": [
                    data[cl]["batched_tpot"].get(otc, None) for cl in context_lengths
                ],
            }
        )
    benchmark_utils.plot_line_results(
        x_values=context_lengths,
        series_list=tpot_series,
        title="TPOT: Context Length (vLLM)",
        x_label="Context Length (tokens)",
        y_label="Time (seconds)",
        filename=os.path.join(folder, "tpot_context_len_vllm.png"),
    )

    latency_series = []
    for otc in seq_output_tokens:
        latency_series.append(
            {
                "label": f"Latency (Sequential, Output Tokens: {otc})",
                "values": [
                    data[cl]["seq_latency"].get(otc, None) for cl in context_lengths
                ],
            }
        )
    for otc in batched_output_tokens:
        latency_series.append(
            {
                "label": f"Latency (Batched, Output Tokens: {otc})",
                "values": [
                    data[cl]["batched_latency"].get(otc, None) for cl in context_lengths
                ],
            }
        )
    benchmark_utils.plot_bar_results(
        x_values=context_lengths,
        series_list=latency_series,
        title="Latency: Context Length (vLLM)",
        x_label="Context Length (tokens)",
        y_label="Time (seconds)",
        filename=os.path.join(folder, "latency_context_len_vllm.png"),
    )


def main():
    parser = argparse.ArgumentParser(description="vLLM Benchmark script")
    parser.add_argument(
        "--context_lengths",
        type=int,
        nargs="+",
        default=[2048, 4096, 8192, 16384, 32768, 65536, 131072],
    )
    parser.add_argument(
        "--output_token_counts", type=int, nargs="+", default=[128, 1024]
    )
    parser.add_argument(
        "--num_articles",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--dump_file",
        type=str,
        default="context_length_results.csv",
        help="CSV file to dump context length experiment results.",
    )

    args = parser.parse_args()
    folder = "context_length_benchmark_plots"
    os.makedirs(folder, exist_ok=True)
    dump_file = os.path.join(folder, args.dump_file)
    for context_len in args.context_lengths:
        run(context_len, args.num_articles, args.output_token_counts, dump_file)
    graph_context_length_results(folder, dump_file)


if __name__ == "__main__":
    main()
