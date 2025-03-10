import argparse
import gc
import os
import sys
import numpy as np
from qdrant_client import models
from qdrant_client.models import VectorParams, Distance, PointStruct, SearchRequest

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import QdrantRetriever
from tests.benchmarks import benchmark_utils


def main(c4_dir, batch_size, num_trials, num_queries, n_results, distance_metric):
    embedding_dim = 768
    random_ef = benchmark_utils.RandomEmbeddingFunction(dim=embedding_dim)

    retriever = QdrantRetriever(":memory:")
    collection_name = f"c4_collection_qdrant_{distance_metric}"
    retriever.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=embedding_dim,
            distance=(
                Distance.EUCLID if distance_metric == "euclid" else Distance.COSINE
            ),
        ),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
    )

    queries = [
        random_ef(q)[0] for q in benchmark_utils.load_c4_articles(c4_dir, num_queries)
    ]
    c4_generator = benchmark_utils.iter_c4_articles(c4_dir)
    total_docs_so_far = 0

    x_values = []
    series_results = {n: {"batched": [], "unbatched": []} for n in n_results}

    while True:
        try:
            docs_buffer = [next(c4_generator) for _ in range(batch_size)]
            total_docs_so_far += len(docs_buffer)

            print(f"Adding {total_docs_so_far} documents...")
            start_id = total_docs_so_far - len(docs_buffer)
            embedding_matrix = np.random.rand(len(docs_buffer), embedding_dim).tolist()
            retriever.client.upsert(
                collection_name=collection_name,
                points=[
                    PointStruct(
                        id=start_id + i,
                        vector=embedding_matrix[i],
                        payload={"article": doc},
                    )
                    for i, doc in enumerate(docs_buffer)
                ],
            )
            x_values.append(total_docs_so_far)

            for n in n_results:
                batched_latency = 0.0
                unbatched_latency = 0.0

                print(f"--- Running benchmark queries for n_results={n} ---")
                for _ in range(num_trials):
                    b_time, _ = benchmark_utils.qdrant_batched_query(
                        retriever,
                        collection_name,
                        requests=[
                            SearchRequest(vector=v, limit=n, with_payload=True)
                            for v in queries
                        ],
                    )
                    batched_latency += b_time

                    ub_time, _ = benchmark_utils.qdrant_unbatched_query(
                        retriever, collection_name, queries, n
                    )
                    unbatched_latency += ub_time

                batched_latency /= num_trials
                unbatched_latency /= num_trials

                print(
                    f"Latency (Batched): {batched_latency}s, Latency (Unbatched): {unbatched_latency}s"
                )

                series_results[n]["batched"].append(batched_latency)
                series_results[n]["unbatched"].append(unbatched_latency)

                gc.collect()

        except StopIteration:
            print("No more documents to index.")
            break
        except KeyboardInterrupt:
            print("Control-C detected. Plotting results before exit...")
            break

    series_list = []
    for n in n_results:
        series_list.append(
            {
                "label": f"Batched Query (N={n})",
                "values": series_results[(n, "batched")],
            }
        )
        series_list.append(
            {
                "label": f"Unbatched Query (N={n})",
                "values": series_results[(n, "unbatched")],
            }
        )

    print(series_list)

    benchmark_utils.plot_bar_results(
        x_values=x_values,
        series_list=series_list,
        title=f"Qdrant: Latency vs. Number of Documents ({distance_metric})",
        x_label="Number of Documents",
        y_label="Latency (seconds)",
        filename=f"qdrant_latency_{distance_metric}.png",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--c4_dir", type=str, default="/users/lap3865/c4/realnewslike")
    parser.add_argument("--batch_size", type=int, default=40000)
    parser.add_argument("--num_trials", type=int, default=3)
    parser.add_argument("--num_queries", type=int, default=20)
    parser.add_argument("--n_results", type=int, nargs="+", default=[5, 10])
    parser.add_argument(
        "--distance_metric", type=str, choices=["cosine", "euclid"], default="cosine"
    )
    args = parser.parse_args()

    main(
        c4_dir=args.c4_dir,
        batch_size=args.batch_size,
        num_trials=args.num_trials,
        num_queries=args.num_queries,
        n_results=args.n_results,
        distance_metric=args.distance_metric,
    )
