import argparse
import os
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


def load_files(client, collection_name, num_vectors, documents, embedding_size, c4):
    vectors = np.random.rand(num_vectors, embedding_size).tolist()
    documents = [next(c4) for _ in range(num_vectors)]
    client.upload_collection(
        collection_name=collection_name,
        vectors=vectors,
        payload=documents,
        batch_size=128,
    )


def run(distance, num_trials, n_results, increment, end, num_queries, c4_dir, dim=768):
    file_count = 0
    num_files = [*range(increment, end + 1, increment)]

    client = QdrantRetriever(host="localhost", prefer_grpc=True, timeout=None)
    collection_name = f"qdrant_{distance}"
    reset_collection(client, collection_name, dim, distance)

    times = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for _ in range(num_trials):
        file_count = 0
        c4 = benchmark_utils.iter_c4_articles(c4_dir)

        queries = np.random.rand(num_queries, dim).tolist()
        for _ in range(len(num_files)):
            load_files(client, collection_name, increment, dim, c4)
            file_count += increment
            for n in n_results:
                batched_queries = [
                    SearchRequest(vector=v, limit=n, with_payload=True) for v in queries
                ]

                batch_time = benchmark_utils.qdrant_batched_query(
                    client, collection_name, batched_queries
                )[0]
                times[file_count][n]["batched"].append(batch_time)

                sequential_time = benchmark_utils.qdrant_sequential_query(
                    client, collection_name, queries, n_results=n
                )[0]
                times[file_count][n]["sequential"].append(sequential_time)

    series_list = []
    for n in n_results:
        batched_processing_times = []
        sequential_processing_times = []

        for doc_count in num_files:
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
        x_values=num_files,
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
        default=3,
    )
    parser.add_argument(
        "--increment",
        type=int,
        default=40_000,
    )
    parser.add_argument(
        "--end",
        type=int,
        default=400_000,
    )
    parser.add_argument("--num-queries", type=int, default=64)
    parser.add_argument("--n-results", type=int, nargs="+", default=[5, 10])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    for distance in ["cosine", "l2"]:
        run(
            distance,
            args.num_trials,
            args.n_results,
            args.increment,
            args.end,
            args.num_queries,
            args.c4_dir,
        )
