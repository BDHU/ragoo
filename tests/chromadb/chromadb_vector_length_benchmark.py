import numpy as np
import argparse
import sys
import os

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo, tests
from ragoo import ChromaRetriever
from tests.benchmark_utils import plot_results, timer_decorator

def benchmark_chromadb(vector_sizes, num_vectors, num_trials):
    chroma_client = ChromaRetriever()

    avg_query_times = []

    for vector_size in vector_sizes:
        print(f"\nBenchmarking ChromaDB with vector size {vector_size} ({num_trials} trials)")

        collection = chroma_client.get_or_create_collection(name=f"chroma_{vector_size}")

        vectors = np.random.rand(num_vectors, vector_size).tolist()
        ids = [str(i) for i in range(num_vectors)]
        collection.add(ids=ids, embeddings=vectors)

        trial_query_times = []

        for trial in range(num_trials):
            print(f"Trial {trial + 1}/{num_trials}")

            query_vector = np.random.rand(vector_size).tolist()
            @timer_decorator
            def query_vectors():
                return collection.query(query_embeddings=[query_vector], n_results=5)

            query_time, _ = query_vectors()
            trial_query_times.append(query_time)

        avg_query_time = sum(trial_query_times) / num_trials
        avg_query_times.append(avg_query_time)

    return vector_sizes, avg_query_times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark ChromaDB with different vector sizes and multiple trials.")
    parser.add_argument("--start", type=int, default=64, help="Start vector size")
    parser.add_argument("--end", type=int, default=2048, help="End vector size")
    parser.add_argument("--step", type=int, default=64, help="Step size for vector dimensions")
    parser.add_argument("--num_vectors", type=int, default=1000, help="Number of vectors to insert")
    parser.add_argument("--trials", type=int, default=100, help="Number of trials for averaging query time")

    args = parser.parse_args()
    vector_sizes = list(range(args.start, args.end + 1, args.step))

    x_vals, avg_query_times = benchmark_chromadb(vector_sizes, args.num_vectors, args.trials)

    plot_results(
        x_vals,
        [
            {"values": avg_query_times, "label": "Avg Query Time"}
        ],
        title="ChromaDB Query Performance",
        x_label="Vector Dimension",
        y_label="Time (seconds)",
        filename="chromadb_length_benchmark.png"
    )
