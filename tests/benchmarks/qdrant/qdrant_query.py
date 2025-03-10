import argparse
import os
import sys
import numpy as np
import gc
import time
import random
from qdrant_client import QdrantClient, models
from qdrant_client.models import VectorParams, Distance, PointStruct, SearchRequest

sys.path.append(os.environ["WORKSPACE_DIR"])
import ragoo
from ragoo import QdrantRetriever
from tests.benchmarks import benchmark_utils


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--c4_dir", type=str, default="/users/lap3865/c4/realnewslike")
    parser.add_argument("--batch_size", type=int, default=40000)
    parser.add_argument("--num_trials", type=int, default=3)
    parser.add_argument("--num_queries", type=int, default=20)
    parser.add_argument("--n_results", type=int, nargs="+", default=[5, 10])
    args = parser.parse_args()

    embedding_dim = 768
    random_ef = benchmark_utils.RandomEmbeddingFunction(dim=embedding_dim)

    retriever = QdrantRetriever(":memory:")
    distance_name = "euclid"
    collection_name = f"c4_collection_qdrant_{distance_name}"
    retriever.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=embedding_dim, distance=Distance.EUCLID),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
    )

    query_texts = benchmark_utils.load_c4_articles(args.c4_dir, args.num_queries)
    precomputed_query_vectors = [random_ef(q)[0] for q in query_texts]

    c4_generator = benchmark_utils.iter_c4_articles(args.c4_dir)
    total_docs_so_far = 0

    x_values = []
    series_results = {n: {"batched": [], "unbatched": []} for n in args.n_results}

    while True:
        try:
            docs_buffer = [next(c4_generator) for _ in range(args.batch_size)]
            total_docs_so_far += len(docs_buffer)
            print(f"Indexed {total_docs_so_far} documents...")

            start_id = total_docs_so_far - len(docs_buffer)
            embedding_matrix = np.random.rand(len(docs_buffer), embedding_dim).tolist()

            points = [
                PointStruct(
                    id=start_id + i,
                    vector=embedding_matrix[i],
                    payload={"article": doc},
                )
                for i, doc in enumerate(docs_buffer)
            ]

            retriever.client.upsert(collection_name=collection_name, points=points)
            x_values.append(total_docs_so_far)

            for n in args.n_results:
                batched_latency = 0.0
                unbatched_latency = 0.0

                print(f"--- Running benchmark queries for n_results={n} ---")
                for _ in range(args.num_trials):
                    b_time, _ = benchmark_utils.qdrant_batched_query(
                        retriever,
                        collection_name,
                        requests=[
                            SearchRequest(vector=v, limit=n, with_payload=True)
                            for v in precomputed_query_vectors
                        ],
                    )
                    batched_latency += b_time

                    ub_time, _ = benchmark_utils.qdrant_unbatched_query(
                        retriever, collection_name, precomputed_query_vectors, n
                    )
                    unbatched_latency += ub_time

                batched_latency /= args.num_trials
                unbatched_latency /= args.num_trials

                print(
                    f"n_results={n}: Batched Latency: {batched_latency:.4f}s, Unbatched Latency: {unbatched_latency:.4f}s"
                )

                series_results[n]["batched"].append(batched_latency)
                series_results[n]["unbatched"].append(unbatched_latency)

        except StopIteration:
            print("No more documents to index.")
            break
        except KeyboardInterrupt:
            print("Control-C detected. Plotting results before exit...")
            break
    print("Just in case:", series_results)
    min_length = len(x_values)
    for n in args.n_results:
        min_length = min(
            min_length,
            len(series_results[n]["batched"]),
            len(series_results[n]["unbatched"]),
        )

    x_values = x_values[:min_length]

    series_list = []
    for n in args.n_results:
        batched_vals = series_results[n]["batched"][:min_length]
        unbatched_vals = series_results[n]["unbatched"][:min_length]
        series_list.append({"label": f"Batched Query (N={n})", "values": batched_vals})
        series_list.append(
            {"label": f"Unbatched Query (N={n})", "values": unbatched_vals}
        )

    print("Series:", series_list)

    benchmark_utils.plot_bar_results(
        x_values=x_values,
        series_list=series_list,
        title=f"Qdrant Latency vs. Number of Indexed Documents ({distance_name})",
        x_label="Number of Documents",
        y_label="Latency (seconds)",
        filename=f"qdrant_latency_{distance_name}.png",
    )


if __name__ == "__main__":
    main()
