import argparse
import os
import random
import sys
import numpy as np
from collections import defaultdict
from qdrant_client.models import VectorParams, Distance, SearchRequest

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import QdrantRetriever
from tests.benchmarks import benchmark_utils


def reset_collection(client, collection_name, embedding_size, distance):
    if distance == "cosine":
        distance = Distance.COSINE
    elif distance == "l2":
        distance = Distance.EUCLID
    else:
        raise ValueError(f"Distance {distance} is not valid.")

    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=embedding_size,
            distance=distance,
            on_disk=True,
        ),
    )


def load_files(client, collection_name, num_vectors, embedding_size, c4):
    vectors = np.random.rand(num_vectors, embedding_size).tolist()
    documents = [{"text": next(c4)} for _ in range(num_vectors)]
    client.upload_collection(
        collection_name=collection_name,
        vectors=vectors,
        payload=documents,
        batch_size=128,
    )
    warmup(client, embedding_size, collection_name)


def warmup(client, dim, collection_name, num_queries=16):
    queries = np.random.rand(num_queries, dim).tolist()
    benchmark_utils.qdrant_sequential_query(
        client, collection_name, queries, n_results=1
    )


def run(distance, num_trials, n_results, num_queries, c4_dir, dim=768):
    num_files = [5_000, 10_000, 20_000, 40_000, 80_000]
    sorted_doc_counts = num_files.copy()

    client = QdrantRetriever(host="localhost", prefer_grpc=True, timeout=None)
    times = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for trial in range(num_trials):
        np.random.seed(trial)
        random.shuffle(num_files)

        queries = np.random.rand(num_queries, dim).tolist()
        c4 = benchmark_utils.iter_c4_articles(c4_dir)

        for doc_count in num_files:
            collection_name = f"qdrant_{distance}_{doc_count}"

            reset_collection(client, collection_name, dim, distance)
            load_files(client, collection_name, doc_count, dim, c4)

            for n in n_results:
                batched_queries = [
                    SearchRequest(vector=v, limit=n, with_payload=True) for v in queries
                ]
                batch_time = benchmark_utils.qdrant_batched_query(
                    client, collection_name, batched_queries
                )[0]
                times[doc_count][n]["batched"].append(batch_time)

                sequential_time = benchmark_utils.qdrant_sequential_query(
                    client, collection_name, queries, n_results=n
                )[0]
                times[doc_count][n]["sequential"].append(sequential_time)

    series_list = []
    for n in n_results:
        batched_processing_times = []
        sequential_processing_times = []

        for doc_count in sorted_doc_counts:
            batch_times = times[doc_count][n]["batched"]
            seq_times = times[doc_count][n]["sequential"]
            batched_processing_times.append(sum(batch_times) / len(batch_times))
            sequential_processing_times.append(sum(seq_times) / len(seq_times))

        series_list.append(
            {
                "label": f"Batched Processing (n={n})",
                "values": batched_processing_times,
            }
        )
        series_list.append(
            {
                "label": f"Sequential Processing (n={n})",
                "values": sequential_processing_times,
            }
        )

    benchmark_utils.plot_line_results(
        x_values=sorted_doc_counts,
        series_list=series_list,
        x_label="Number of Documents",
        y_label="Processing Time (s)",
        filename=f"qdrant_{distance}",
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--c4-dir",
        type=str,
        default="/home/luis/c4/realnewslike",
    )
    parser.add_argument(
        "--num-trials",
        type=int,
        default=1,
    )
    parser.add_argument("--num-queries", type=int, default=32)
    parser.add_argument("--n-results", type=int, nargs="+", default=[5, 10])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    for distance in ["cosine", "l2"]:
        run(
            distance,
            args.num_trials,
            args.n_results,
            args.num_queries,
            args.c4_dir,
        )
