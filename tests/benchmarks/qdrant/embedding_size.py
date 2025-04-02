import argparse
import os
import sys
import numpy as np
from collections import defaultdict
from qdrant_client.models import VectorParams, SearchRequest, Distance

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import QdrantRetriever
from tests.benchmarks import benchmark_utils


def reset_collection(client, collection_name, vectors, payload, embedding_size):
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=embedding_size,
            distance=Distance.COSINE,
            on_disk=True,
        ),
    )
    client.upload_collection(
        collection_name=collection_name,
        vectors=vectors,
        payload=payload,
        batch_size=128,
    )


def run(num_trials, embedding_sizes, documents, batch_size):
    client = QdrantRetriever(host="localhost", prefer_grpc=True, timeout=None)

    batch_times = defaultdict(list)
    sequential_times = defaultdict(list)

    for embedding_size in embedding_sizes:
        collection_name = f"qdrant_{embedding_size}"
        embedding_matrix = np.random.rand(len(documents), embedding_size).tolist()
        reset_collection(
            client, collection_name, embedding_matrix, embedding_size, payload=documents
        )

        queries = np.random.rand(batch_size, embedding_size).tolist()
        batched_queries = [
            SearchRequest(vector=v, limit=1, with_payload=True) for v in queries
        ]

        for _ in range(num_trials):
            batched_time = benchmark_utils.qdrant_batched_query(
                client,
                collection_name,
                requests=batched_queries,
            )[0]
            batch_times[embedding_size].append(batched_time)

            sequential_time = benchmark_utils.qdrant_sequential_query(
                client, collection_name, queries, n_results=1
            )[0]
            sequential_times[embedding_size].append(sequential_time)

    batched_processing_times = [
        sum(batch_times[es]) / len(batch_times[es]) for es in embedding_sizes
    ]
    sequential_processing_times = [
        sum(sequential_times[es]) / len(sequential_times[es]) for es in embedding_sizes
    ]

    print(
        f"Embedding sizes: {embedding_sizes}\nBatched Processing Times: {batched_processing_times}\nSequential Processing Times: {sequential_processing_times}"
    )

    benchmark_utils.plot_line_results(
        embedding_sizes,
        [
            {"label": "Batched Processing", "values": batched_processing_times},
            {"label": "Sequential Processing", "values": sequential_processing_times},
        ],
        x_label="Embedding Size",
        y_label="Processing Time (s)",
        filename="qdrant_embedding_size.png",
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--c4-dir",
        type=str,
        default="/home/luis/c4/realnewslike",
    )
    parser.add_argument("--num-of-docs", type=int, default=10_000)
    parser.add_argument(
        "--num-trials",
        type=int,
        default=3,
    )
    parser.add_argument("--start", type=int, default=64, help="Start embedding size")
    parser.add_argument("--end", type=int, default=4096, help="End embedding size")
    parser.add_argument("--batch_size", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    embedding_sizes = []
    size = args.start
    while size <= args.end:
        embedding_sizes.append(size)
        size *= 2

    np.random.seed(42)
    documents = benchmark_utils.load_c4_articles(args.c4_dir, args.num_of_docs)
    run(args.num_trials, embedding_sizes, documents, args.batch_size)
