import gc
import argparse
import sys
import os

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

sys.path.append(os.environ.get("WORKSPACE_DIR", ""))

import tests
from tests.benchmarks import benchmark_utils

def benchmark_qdrant(vector_sizes, num_vectors, num_trials, limit=5):
    client = QdrantClient(":memory:")
    avg_query_times = []

    for vector_size in vector_sizes:
        print(f"\n[Benchmark] Qdrant | Dim: {vector_size} | Trials: {num_trials}")

        collection_name = f"qdrant_{vector_size}"

        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)

        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        )

        train_vectors = np.random.rand(num_vectors, vector_size).tolist()
        points = [PointStruct(id=i, vector=vec) for i, vec in enumerate(train_vectors)]
        client.upsert(collection_name=collection_name, points=points)

        del train_vectors, points
        gc.collect()

        trial_times = []

        for trial in range(num_trials):
            print(f"  Trial {trial + 1}/{num_trials}")
            query_vector = np.random.rand(vector_size).tolist()


            @benchmark_utils.timer_decorator
            def search_query():
                return client.search(
                    collection_name=collection_name,
                    query_vector=query_vector,
                    limit=limit
                )

            elapsed, _ = search_query()
            trial_times.append(elapsed)

        avg_time = sum(trial_times) / num_trials
        avg_query_times.append(avg_time)

        del trial_times, query_vector
        gc.collect()

    return vector_sizes, avg_query_times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qdrant Benchmark")
    parser.add_argument("--start", type=int, default=64, help="Start vector size")
    parser.add_argument("--end", type=int, default=2048, help="End vector size")
    parser.add_argument("--step", type=int, default=64, help="Step size for vector dimensions")
    parser.add_argument("--num_vectors", type=int, default=1000, help="Number of vectors to insert")
    parser.add_argument("--trials", type=int, default=100, help="Number of trials for averaging query time")

    args = parser.parse_args()
    vector_sizes = list(range(args.start, args.end + 1, args.step))

    x_vals, avg_query_times = benchmark_qdrant(vector_sizes, args.num_vectors, args.trials)

    benchmark_utils.plot_line_results(
        x_vals,
        [{"values": avg_query_times, "label": "Avg Query Time"}],
        title="Qdrant Query Performance",
        x_label="Embedding Size",
        y_label="Time (seconds)",
        filename="qdrant_embedding_size_benchmark.png"
    )

    gc.collect()
