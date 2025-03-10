import numpy as np
import argparse
import sys
import os

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo, tests
from ragoo import ChromaRetriever
from tests.benchmarks import benchmark_utils

def benchmark_chromadb(embedding_sizes, num_embeddings, num_trials, batch_size, c4_dir):
    avg_query_times = []
    avg_batch_query_times = []

    articles = benchmark_utils.load_c4_articles(c4_dir, num_embeddings + batch_size)
    query_batch = articles[:batch_size]
    for embedding_size in embedding_sizes:
        print(f"\nBenchmarking ChromaDB with embedding size {embedding_size} ({num_trials} trials)")

        client = ChromaRetriever(
            collection_name=f"chroma_{embedding_size}",
            embedding_function=benchmark_utils.RandomEmbeddingFunction(dim=embedding_size)
        )

        client.add(ids=[str(i) for i in range(num_embeddings)], documents=articles[batch_size:])
        trial_query_times = []
        trial_batch_query_times = []

        for trial in range(num_trials):
            print(f"Trial {trial + 1}/{num_trials}")

            query_time, _ = benchmark_utils.unbatched_query(client, query_batch, n_results=5)
            batch_query_time, _ = benchmark_utils.batched_query(client, query_batch, n_results=5)

            trial_query_times.append(query_time)
            trial_batch_query_times.append(batch_query_time)

        avg_query_time = sum(trial_query_times) / num_trials
        avg_batch_query_time = sum(trial_batch_query_times) / num_trials
        
        avg_query_times.append(avg_query_time)
        avg_batch_query_times.append(avg_batch_query_time)

    return embedding_sizes, avg_query_times, avg_batch_query_times

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark ChromaDB with different embedding sizes and multiple trials.")
    parser.add_argument(
        "--c4_dir",
        type=str,
        default="/users/lap3865/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )
    parser.add_argument("--start", type=int, default=64, help="Start embedding size")
    parser.add_argument("--end", type=int, default=8192, help="End embedding size")
    parser.add_argument("--num_vectors", type=int, default=10000, help="Number of vectors to insert")
    parser.add_argument("--trials", type=int, default=100, help="Number of trials for averaging query time")
    parser.add_argument("--batch_size", type=int, default=20, help="Number of queries per batch")
    
    args = parser.parse_args()
    
    embedding_sizes = []
    size = args.start
    while size <= args.end:
        embedding_sizes.append(size)
        size *= 2

    x_vals, avg_query_times, avg_batch_query_times = benchmark_chromadb(
        embedding_sizes, args.num_vectors, args.trials, args.batch_size, args.c4_dir
    )

    print("Embedding Sizes:", x_vals)
    print("Average Query Latency (Single Query):", avg_query_times)
    print("Average Query Latency (Batch Size {}):".format(args.batch_size), avg_batch_query_times)

    benchmark_utils.plot_line_results(
        x_vals,
        [
            {"values": avg_query_times, "label": "Single Query Latency"},
            {"values": avg_batch_query_times, "label": "Batched Query Latency"}
        ],
        title="Performance Evaluation of ChromaDB: Single vs. Batched Queries",
        x_label="Embedding Dimension Size",
        y_label="Query Latency (seconds)",
        filename="chromadb_performance_comparison.png"
    )
