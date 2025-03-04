import subprocess
import argparse
import sys
import os
import csv
from collections import defaultdict

sys.path.append(os.environ["WORKSPACE_DIR"])

import tests
from tests import benchmark_utils


def run(context_len, num_articles, output_token_counts, dump_file):
    print(f"Starting context_len={context_len}")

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
        ] + list(map(str, output_token_counts)),
        capture_output=True,
        text=True,
    )

    if process.returncode != 0:
        raise RuntimeError(f"Error occurred with context_len={context_len}: {process.stderr}")



def graph_context_length_results(folder, dump_file):
    data = defaultdict(lambda: {"context_length": [], "avg_ttft": {}, "avg_tpot": {}, "total_service_time": {}})
    
    with open(dump_file, "r") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            context_length = int(row["context_length"])
            output_token_count = int(row["output_token_count"])
            
            if context_length not in data:
                data[context_length]["avg_ttft"] = {}
                data[context_length]["avg_tpot"] = {}
                data[context_length]["total_service_time"] = {}
            
            data[context_length]["avg_ttft"][output_token_count] = float(row["avg_ttft"])
            data[context_length]["avg_tpot"][output_token_count] = float(row["avg_tpot"])
            data[context_length]["total_service_time"][output_token_count] = float(row["total_service_time"])
    
    context_lengths = sorted(data.keys())
    
    # Plot TTFT
    benchmark_utils.plot_line_results(
        x_values=context_lengths,
        series_list=[
            {"label": f"TTFT (Output Tokens: {otc})", "values": [data[cl]["avg_ttft"].get(otc, None) for cl in context_lengths]}
            for otc in {otc for cl in data for otc in data[cl]["avg_ttft"]}
        ],
        title="TTFT: Sequential vs. Batch (vLLM)",
        x_label="Context Length (tokens)",
        y_label="Time (seconds)",
        filename=os.path.join(folder, "ttft_context_len_vllm.png"),
    )
    
    # Plot TPOT
    benchmark_utils.plot_line_results(
        x_values=context_lengths,
        series_list=[
            {"label": f"TPOT (Output Tokens: {otc})", "values": [data[cl]["avg_tpot"].get(otc, None) for cl in context_lengths]}
            for otc in {otc for cl in data for otc in data[cl]["avg_tpot"]}
        ],
        title="TPOT: Sequential vs. Batch (vLLM)",
        x_label="Context Length (tokens)",
        y_label="Time (seconds)",
        filename=os.path.join(folder, "tpot_context_len_vllm.png"),
    )
    
    # Plot Total Service Time
    benchmark_utils.plot_bar_results(
        x_values=context_lengths,
        series_list=[
            {"label": f"Total Time (Output Tokens: {otc})", "values": [data[cl]["total_service_time"].get(otc, None) for cl in context_lengths]}
            for otc in {otc for cl in data for otc in data[cl]["total_service_time"]}
        ],
        title="Total Service Time: Sequential vs. Batch (vLLM)",
        x_label="Context Length (tokens)",
        y_label="Time (seconds)",
        filename=os.path.join(folder, "total_time_context_len_vllm.png"),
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
