import argparse
import os
import sys
import numpy as np
from qdrant_client import models
from qdrant_client.models import VectorParams, PointStruct, SearchRequest, Distance

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import QdrantRetriever
from tests.benchmarks import benchmark_utils


def main(embedding_sizes, num_embeddings, num_trials, batch_size, c4_dir):
    seq_query_times = []
    batch_query_times = []

    documents = benchmark_utils.load_c4_articles(c4_dir, num_embeddings + batch_size)
    query_batch = [random_ef(q)[0] for q in documents[:batch_size]]
    for embedding_size in embedding_sizes:
        print(
            f"\n--- Benchmarking Qdrant with embedding size {embedding_size} ({num_trials} trials) ---"
        )

        random_ef = benchmark_utils.RandomEmbeddingFunction(dim=embedding_size)
        client = QdrantRetriever(":memory:")
        collection_name = f"qdrant_{embedding_size}"
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=embedding_size, distance=Distance.DOT),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
        )

        articles = documents[batch_size:]
        embedding_matrix = np.random.rand(len(articles), embedding_size).tolist()
        client.client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=i, vector=embedding_matrix[i], payload={"article": articles[i]}
                )
                for i in range(len(articles))
            ],
        )

        batched_total = 0.0
        unbatched_total = 0.0

        for trial in range(num_trials):
            print(f"Trial {trial+1}/{num_trials}")

            batched_time, _ = benchmark_utils.qdrant_batched_query(
                client,
                collection_name,
                requests=[
                    SearchRequest(vector=v, limit=5, with_payload=True)
                    for v in query_batch
                ],
            )
            batched_total += batched_time

            unbatched_time, _ = benchmark_utils.qdrant_unbatched_query(
                client, collection_name, query_batch, 5
            )
            unbatched_total += unbatched_time

        avg_batched = batched_total / num_trials
        avg_unbatched = unbatched_total / num_trials

        batch_query_times.append(avg_batched)
        seq_query_times.append(avg_unbatched)

        print(
            f"Embedding size {embedding_size}: Batched Query Latency: {avg_batched:.4f}s, "
            f"Unbatched Query Latency: {avg_unbatched:.4f}s"
        )

    return seq_query_times, batch_query_times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark Qdrant with different embedding sizes and multiple trials."
    )
    parser.add_argument(
        "--c4_dir",
        type=str,
        default="/users/lap3865/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )
    parser.add_argument("--start", type=int, default=64, help="Start embedding size")
    parser.add_argument("--end", type=int, default=8192, help="End embedding size")
    parser.add_argument(
        "--num_embeddings", type=int, default=10000, help="Number of embeddings to insert"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=20,
        help="Number of trials for averaging query time",
    )
    parser.add_argument(
        "--batch_size", type=int, default=20, help="Number of queries per batch"
    )

    args = parser.parse_args()

    embedding_sizes = []
    size = args.start
    while size <= args.end:
        embedding_sizes.append(size)
        size *= 2

    seq_query_times, batch_query_times = main(
        embedding_sizes,
        args.num_embeddings,
        args.trials,
        args.batch_size,
        args.c4_dir,
        args.n_results,
    )

    benchmark_utils.plot_line_results(
        embedding_sizes,
        [
            {"values": seq_query_times, "label": "Unbatched Query Latency"},
            {"values": batch_query_times, "label": "Batched Query Latency"},
        ],
        title="Qdrant: Embedding Size vs. Query Latency",
        x_label="Embedding Size",
        y_label="Latency (seconds)",
        filename="qdrant_embedding_size.png",
    )
