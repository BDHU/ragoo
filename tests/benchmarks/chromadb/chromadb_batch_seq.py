import argparse
import os
import sys
import gc
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
import tests
from ragoo import ChromaRetriever
from tests.benchmarks import benchmark_utils


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--c4_dir",
        type=str,
        default="/users/lap3865/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )
    parser.add_argument(
        "--query_batch_sizes",
        type=int,
        nargs="+",
        default=[100, 1000, 5000, 15000],
        help="Number of query texts per batch for evaluation.",
    )
    parser.add_argument(
        "--index_size", type=int, default=40000, help="Number of documents to index."
    )
    parser.add_argument(
        "--num_trials",
        type=int,
        default=5,
        help="Number of trials for averaging latency measurements.",
    )
    args = parser.parse_args()

    total_queries_needed = max(args.query_batch_sizes)
    total_docs_needed = args.index_size + total_queries_needed

    print(f"Loading {total_docs_needed} documents from {args.c4_dir}...")
    all_documents = benchmark_utils.load_c4_articles(args.c4_dir, total_docs_needed)

    index_documents = all_documents[: args.index_size]
    query_pool = all_documents[args.index_size : args.index_size + total_queries_needed]

    chroma_client = ChromaRetriever(
        collection_name="c4_index_collection",
        embedding_function=benchmark_utils.RandomEmbeddingFunction(dim=768),
    )
    chroma_client.add(
        ids=[f"doc_{i}" for i in range(args.index_size)], documents=index_documents
    )

    batched_latencies = []
    unbatched_latencies = []

    for batch_size in args.query_batch_sizes:
        print(f"\nEvaluating with query batch size {batch_size}...")
        current_queries = query_pool[:batch_size]
        batched_total = 0.0
        unbatched_total = 0.0
        for _ in range(args.num_trials):
            batch_time, _ = benchmark_utils.batched_query(
                chroma_client, current_queries, 5
            )
            batched_total += batch_time
            unbatch_time, _ = benchmark_utils.unbatched_query(
                chroma_client, current_queries, 5
            )
            unbatched_total += unbatch_time
        batched_avg = batched_total / args.num_trials
        unbatched_avg = unbatched_total / args.num_trials
        batched_latencies.append(batched_avg)
        unbatched_latencies.append(unbatched_avg)
        print(f"Batched latency (batch size {batch_size}): {batched_avg:.4f} s")
        print(f"Unbatched latency (batch size {batch_size}): {unbatched_avg:.4f} s")

    filename = "batched_unbatched_latency_plot.png"
    benchmark_utils.plot_line_results(
        x_values=args.query_batch_sizes,
        series_list=[
            {"label": "Batched Query", "values": batched_latencies},
            {"label": "Unbatched Query", "values": unbatched_latencies},
        ],
        title="ChromaDB Batched vs. Unbatched Query Latency",
        x_label="Number of Query Texts",
        y_label="Latency (seconds)",
        filename=filename,
    )
    print(f"\nExperiment completed. Plot saved as '{filename}'.")

    del chroma_client
    gc.collect()


if __name__ == "__main__":
    main()
