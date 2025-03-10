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


def benchmark_qdrant(embedding_sizes, num_embeddings, num_trials, batch_size, c4_dir, n_results=5):
    avg_query_times = []
    avg_batch_query_times = []

    articles = benchmark_utils.load_c4_articles(c4_dir, num_embeddings + batch_size)
    query_batch = articles[:batch_size]

    for embedding_dim in embedding_sizes:
        print(f"\nBenchmarking Qdrant with embedding size {embedding_dim} ({num_trials} trials)")

        random_ef = benchmark_utils.RandomEmbeddingFunction(dim=embedding_dim)

        retriever = QdrantRetriever(":memory:")
        collection_name = f"c4_collection_qdrant_{embedding_dim}"
        retriever.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=embedding_dim, distance=Distance.DOT),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
        )

        docs_to_index = articles[batch_size:]
        num_docs = len(docs_to_index)
        print(f"Indexing {num_docs} documents for embedding size {embedding_dim}...")

        embedding_matrix = np.random.rand(num_docs, embedding_dim).tolist()
        points = [
            PointStruct(
                id=i,
                vector=embedding_matrix[i],
                payload={"article": docs_to_index[i]}
            )
            for i in range(num_docs)
        ]
        retriever.client.upsert(collection_name=collection_name, points=points)

        precomputed_query_vectors = [random_ef(q)[0] for q in query_batch]

        batched_total = 0.0
        unbatched_total = 0.0

        for trial in range(num_trials):
            print(f"Trial {trial+1}/{num_trials} for embedding size {embedding_dim}")

            search_requests = [
                SearchRequest(vector=v, limit=n_results, with_payload=True)
                for v in precomputed_query_vectors
            ]
            batched_time, _ = benchmark_utils.qdrant_batched_query(
                retriever, collection_name, requests=search_requests
            )
            batched_total += batched_time

            unbatched_time, _ = benchmark_utils.qdrant_unbatched_query(
                retriever, collection_name, precomputed_query_vectors, n_results
            )
            unbatched_total += unbatched_time

        avg_batched = batched_total / num_trials
        avg_unbatched = unbatched_total / num_trials

        avg_batch_query_times.append(avg_batched)
        avg_query_times.append(avg_unbatched)

        print(f"Embedding size {embedding_dim}: Batched Query Latency: {avg_batched:.4f}s, "
              f"Unbatched Query Latency: {avg_unbatched:.4f}s")

    return embedding_sizes, avg_query_times, avg_batch_query_times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Qdrant with different embedding sizes and multiple trials.")
    parser.add_argument(
        "--c4_dir",
        type=str,
        default="/users/lap3865/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )
    parser.add_argument("--start", type=int, default=64, help="Start embedding size")
    parser.add_argument("--end", type=int, default=8192, help="End embedding size")
    parser.add_argument("--num_vectors", type=int, default=10000, help="Number of vectors to insert")
    parser.add_argument("--trials", type=int, default=3, help="Number of trials for averaging query time")
    parser.add_argument("--batch_size", type=int, default=20, help="Number of queries per batch")
    parser.add_argument("--n_results", type=int, default=5, help="Number of results to retrieve per query")
    
    args = parser.parse_args()

    embedding_sizes = []
    size = args.start
    while size <= args.end:
        embedding_sizes.append(size)
        size *= 2

    x_vals, avg_query_times, avg_batch_query_times = benchmark_qdrant(
        embedding_sizes, args.num_vectors, args.trials, args.batch_size, args.c4_dir, args.n_results
    )

    print("Embedding Sizes:", x_vals)
    print("Average Unbatched Query Latency:", avg_query_times)
    print("Average Batched Query Latency:", avg_batch_query_times)

    benchmark_utils.plot_line_results(
        x_vals,
        [
            {"values": avg_query_times, "label": "Unbatched Query Latency"},
            {"values": avg_batch_query_times, "label": "Batched Query Latency"}
        ],
        title="Performance Evaluation of Qdrant: Unbatched vs. Batched Queries across Embedding Dimensions",
        x_label="Embedding Dimension Size",
        y_label="Query Latency (seconds)",
        filename="qdrant_performance_comparison.png"
    )
