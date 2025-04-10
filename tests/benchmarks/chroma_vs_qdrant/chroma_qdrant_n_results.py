import argparse
import os
import sys
import numpy as np

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from data.dataloader import load_c4_articles
from ragoo import ChromaRetriever, QdrantRetriever
from tests.benchmarks import benchmark_utils
from qdrant_client.models import VectorParams, Distance


def load_files_chroma(client, documents, embeddings):
    num_of_files = len(documents)
    file_count = 0
    batch_size = 5000
    documents = [str(doc["text"]) for doc in documents]
    for start in range(0, num_of_files, batch_size):
        current_batch_size = min(batch_size, num_of_files - start)
        client.add(
            ids=[str(file_count + i) for i in range(current_batch_size)],
            documents=documents[start : start + current_batch_size],
            embeddings=embeddings[start : start + current_batch_size],
        )
        file_count += current_batch_size


def load_files_qdrant(client, collection_name, documents, embeddings):
    client.upload_collection(
        collection_name=collection_name,
        vectors=embeddings,
        payload=documents,
        batch_size=512,
    )


def run_chroma(client, num_trials, queries, n_results):
    sequential_processing_time = 0

    for _ in range(num_trials):

        sequential_time = benchmark_utils.chroma_sequential_query(
            client, n_results=n_results, query_embeddings=queries
        )[0]
        sequential_processing_time += sequential_time

    return sequential_processing_time / num_trials


def run_qdrant(client, collection_name, num_trials, queries, n_results):
    sequential_processing_time = 0

    for _ in range(num_trials):
        sequential_time = benchmark_utils.qdrant_sequential_query(
            client, collection_name, queries, n_results
        )[0]
        sequential_processing_time += sequential_time

    return sequential_processing_time / num_trials


def reset_collection_qdrant(client, collection_name, embedding_size, distance):
    if distance == "cosine":
        distance_enum = Distance.COSINE
    elif distance == "l2":
        distance_enum = Distance.EUCLID
    else:
        raise ValueError(f"Distance {distance} is not valid.")
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=embedding_size,
            distance=distance_enum,
            on_disk=True,
        ),
    )


def run(distance, num_trials, num_queries, n_results, c4_dir, dim=768):
    documents = load_c4_articles(c4_dir, 40_000, processing=lambda doc: {"text": doc})
    embeddings = np.random.random((len(documents), dim)).tolist()

    qdrant_client = QdrantRetriever(host="localhost", prefer_grpc=True, timeout=None)
    qdrant_collection_name = "qdrant_n_results"
    reset_collection_qdrant(qdrant_client, qdrant_collection_name, dim, distance)
    load_files_qdrant(qdrant_client, qdrant_collection_name, documents, embeddings)

    chroma_collection_name = "qdrant_n_results"
    chroma_client = ChromaRetriever(
        collection_name=chroma_collection_name,
        embedding_function=benchmark_utils.RandomEmbeddingFunction(dim),
    )
    load_files_chroma(chroma_client, documents, embeddings)

    qdrant_seq_times = []
    chroma_seq_times = []

    series_list = []
    query_embeddings = np.random.random((num_queries, dim)).tolist()

    for n in n_results:
        qdrant_seq = run_qdrant(
            qdrant_client,
            qdrant_collection_name,
            num_trials,
            query_embeddings,
            n,
        )
        qdrant_seq_times.append(qdrant_seq)

        chroma_seq = run_chroma(chroma_client, num_trials, query_embeddings, n)
        chroma_seq_times.append(chroma_seq)

    series_list = [
        {"label": "Qdrant", "values": qdrant_seq_times},
        {"label": "Chroma", "values": chroma_seq_times},
    ]

    benchmark_utils.plot_bar_results(
        x_values=n_results,
        series_list=series_list,
        x_label="Number of nearest neighbors",
        y_label="Time (s)",
        filename=f"results_n_results_seq.png",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--c4-dir", type=str, default="/home/luis/c4/realnewslike")
    parser.add_argument("--num-trials", type=int, default=3)
    parser.add_argument("--num-queries", type=int, default=32)
    parser.add_argument("--distance", type=str, default="l2", choices=["cosine", "l2"])
    args = parser.parse_args()

    np.random.seed(42)
    n_results = [5, 10, 100, 200]

    run(
        args.distance,
        args.num_trials,
        args.num_queries,
        n_results,
        args.c4_dir,
    )
