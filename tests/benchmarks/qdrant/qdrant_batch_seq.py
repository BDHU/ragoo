import argparse
import os
import sys
import gc
import numpy as np
from qdrant_client import models
from qdrant_client.models import VectorParams, PointStruct, SearchRequest, Distance

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import QdrantRetriever
from tests.benchmarks import benchmark_utils


def main(c4_dir, num_queries, batch_sizes, num_trials):
    embedding_dim = 768
    random_ef = benchmark_utils.RandomEmbeddingFunction(dim=embedding_dim)

    documents = benchmark_utils.load_c4_articles(c4_dir, num_queries + max(batch_sizes))
    queries = [random_ef(q)[0] for q in documents[:num_queries]]
    articles = documents[num_queries:]

    client = QdrantRetriever(":memory:")
    collection_name = "c4_index_collection_qdrant"
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=embedding_dim, distance=Distance.DOT),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
    )

    embedding_matrix = np.random.rand(len(articles), embedding_dim).tolist()
    client.client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=i,
                vector=embedding_matrix[i],
                payload={"article": doc},
            )
            for i, doc in enumerate(articles)
        ],
    )

    batched_latencies = []
    unbatched_latencies = []

    for batch_size in batch_sizes:
        print(f"\n--- Evaluating with query batch size {batch_size} ---")
        batched_total = 0.0
        unbatched_total = 0.0

        current_queries = queries[:batch_size]
        for _ in range(num_trials):
            search_requests = [
                SearchRequest(vector=v, limit=5, with_payload=True)
                for v in current_queries
            ]
            batch_time, _ = benchmark_utils.qdrant_batched_query(
                client, collection_name, requests=search_requests
            )
            batched_total += batch_time

            unbatch_time, _ = benchmark_utils.qdrant_unbatched_query(
                client, collection_name, current_queries, 5
            )
            unbatched_total += unbatch_time

        batched_avg = batched_total / num_trials
        unbatched_avg = unbatched_total / num_trials
        batched_latencies.append(batched_avg)
        unbatched_latencies.append(unbatched_avg)

        print(f"Batched latency (batch size {batch_size}): {batched_avg:.4f} s")
        print(f"Unbatched latency (batch size {batch_size}): {unbatched_avg:.4f} s")

    benchmark_utils.plot_line_results(
        x_values=batch_sizes,
        series_list=[
            {"label": "Batched Query", "values": batched_latencies},
            {"label": "Unbatched Query", "values": unbatched_latencies},
        ],
        title="Qdrant: Batched vs. Unbatched Query Latency",
        x_label="Number of Queries",
        y_label="Latency (seconds)",
        filename="qdrant_batched_unbatched_latency.png",
    )

    del client
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--c4_dir",
        type=str,
        default="/users/lap3865/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )
    parser.add_argument(
        "--batch_sizes",
        type=int,
        nargs="+",
        default=[100, 1000, 5000, 15000, 30000],
    )
    parser.add_argument(
        "--num_queries",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--num_trials",
        type=int,
        default=5,
    )
    args = parser.parse_args()
    main(
        c4_dir=args.c4_dir,
        batch_sizes=args.batch_sizes,
        num_queries=args.num_queries,
        num_trials=args.num_trials,
    )
