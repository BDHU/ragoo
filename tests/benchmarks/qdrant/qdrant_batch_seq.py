import argparse
import os
import sys
import gc
import numpy as np
from pathlib import Path

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
import tests
from ragoo import QdrantRetriever
from tests.benchmarks import benchmark_utils
from qdrant_client import QdrantClient, models
from qdrant_client.models import VectorParams, PointStruct, SearchRequest, Distance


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
        default=[100, 1000, 5000, 15000, 30000],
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

    embedding_dim = 768
    random_ef = benchmark_utils.RandomEmbeddingFunction(dim=embedding_dim)
    qdrant_client = QdrantRetriever(":memory:")

    collection_name = "c4_index_collection_qdrant"
    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=embedding_dim, distance=Distance.DOT),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
    )

    num_docs = len(index_documents)
    print(f"Indexing {num_docs} documents for Qdrant...")
    embedding_matrix = np.random.rand(num_docs, embedding_dim).tolist()
    points = [
        PointStruct(
            id=i,
            vector=embedding_matrix[i],
            payload={"article": doc},
        )
        for i, doc in enumerate(index_documents)
    ]
    qdrant_client.client.upsert(collection_name=collection_name, points=points)

    batched_latencies = []
    unbatched_latencies = []

    for batch_size in args.query_batch_sizes:
        print(f"\nEvaluating with query batch size {batch_size}...")
        current_queries = query_pool[:batch_size]
        precomputed_query_vectors = [random_ef(q)[0] for q in current_queries]

        batched_total = 0.0
        unbatched_total = 0.0
        for _ in range(args.num_trials):
            search_requests = [
                SearchRequest(vector=v, limit=5, with_payload=True)
                for v in precomputed_query_vectors
            ]
            batch_time, _ = benchmark_utils.qdrant_batched_query(
                qdrant_client, collection_name, requests=search_requests
            )
            batched_total += batch_time

            unbatch_time, _ = benchmark_utils.qdrant_unbatched_query(
                qdrant_client, collection_name, precomputed_query_vectors, 5
            )
            unbatched_total += unbatch_time

        batched_avg = batched_total / args.num_trials
        unbatched_avg = unbatched_total / args.num_trials
        batched_latencies.append(batched_avg)
        unbatched_latencies.append(unbatched_avg)
        print(f"Batched latency (batch size {batch_size}): {batched_avg:.4f} s")
        print(f"Unbatched latency (batch size {batch_size}): {unbatched_avg:.4f} s")

    filename = "qdrant_batched_unbatched_latency_plot.png"
    benchmark_utils.plot_line_results(
        x_values=args.query_batch_sizes,
        series_list=[
            {"label": "Batched Query", "values": batched_latencies},
            {"label": "Unbatched Query", "values": unbatched_latencies},
        ],
        title="Qdrant Batched vs. Unbatched Query Latency",
        x_label="Number of Query Texts",
        y_label="Latency (seconds)",
        filename=filename,
    )
    print(f"\nExperiment completed. Plot saved as '{filename}'.")

    del qdrant_client
    gc.collect()


if __name__ == "__main__":
    main()
