import numpy as np
import argparse
import sys
import os

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo, tests
from ragoo import ChromaRetriever
from tests.benchmarks import benchmark_utils

def benchmark_chromadb(embedding_sizes, num_embeddings, num_trials):
    chroma_client = ChromaRetriever()

    avg_query_times = []

    for embedding_size in embedding_sizes:
        print(f"\nBenchmarking ChromaDB with embedding size {embedding_size} ({num_trials} trials)")

        collection = chroma_client.reset_or_create_collection(name=f"chroma_{embedding_size}")

        vectors = np.random.rand(num_embeddings, embedding_size).tolist()
        ids = [str(i) for i in range(num_embeddings)]
        collection.add(ids=ids, embeddings=vectors)

        trial_query_times = []

        for trial in range(num_trials):
            print(f"Trial {trial + 1}/{num_trials}")

            query_vector = np.random.rand(embedding_size).tolist()
            @benchmark_utils.timer_decorator
            def query_vectors():
                return collection.query(query_embeddings=[query_vector], n_results=5)

            query_time, _ = query_vectors()
            trial_query_times.append(query_time)

        avg_query_time = sum(trial_query_times) / num_trials
        avg_query_times.append(avg_query_time)

    return embedding_sizes, avg_query_times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark ChromaDB with different embedding sizes and multiple trials.")
    parser.add_argument("--start", type=int, default=64, help="Start embedding size")
    parser.add_argument("--end", type=int, default=2048, help="End embedding size")
    parser.add_argument("--step", type=int, default=64, help="Step size for embedding size")
    parser.add_argument("--num_vectors", type=int, default=1000, help="Number of vectors to insert")
    parser.add_argument("--trials", type=int, default=100, help="Number of trials for averaging query time")

    args = parser.parse_args()
    embedding_sizes = list(range(args.start, args.end + 1, args.step))

    x_vals, avg_query_times = benchmark_chromadb(embedding_sizes, args.num_vectors, args.trials)

    benchmark_utils.plot_line_results(
        x_vals,
        [
            {"values": avg_query_times, "label": "Avg Query Time"}
        ],
        title="ChromaDB Query Performance",
        x_label="Embedding Size",
        y_label="Time (seconds)",
        filename="chromadb_embedding_size_benchmark.png"
    )
