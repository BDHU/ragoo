import argparse
import os
import sys
import numpy as np

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from data.dataloader import load_c4_articles
from ragoo import ChromaRetriever, QdrantRetriever
from tests.benchmarks import benchmark_utils
from qdrant_client.models import VectorParams, Distance, SearchRequest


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
    batched_processing_time = 0

    for _ in range(num_trials):
        batch_time = benchmark_utils.chroma_batched_query(
            client, n_results=n_results, query_embeddings=queries
        )[0]
        batched_processing_time += batch_time

    return batched_processing_time / num_trials


def run_qdrant(client, collection_name, num_trials, queries, n_results):
    batched_processing_time = 0

    batched_queries = [
        SearchRequest(vector=v, limit=n_results, with_payload=True) for v in queries
    ]
    for _ in range(num_trials):
        batch_time = benchmark_utils.qdrant_batched_query(
            client, collection_name, batched_queries
        )[0]
        batched_processing_time += batch_time

    return batched_processing_time / num_trials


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


def run(distance, num_trials, batch_sizes, n_results, c4_dir, dim=768):
    documents = load_c4_articles(c4_dir, 40_000, processing=lambda doc: {"text": doc})
    embeddings = np.random.random((len(documents), dim)).tolist()

    qdrant_client = QdrantRetriever(host="localhost", prefer_grpc=True, timeout=None)
    qdrant_collection_name = f"qdrant_batch_size"
    reset_collection_qdrant(qdrant_client, qdrant_collection_name, dim, distance)
    load_files_qdrant(qdrant_client, qdrant_collection_name, documents, embeddings)

    chroma_collection_name = f"chroma_batch_size"
    chroma_client = ChromaRetriever(
        collection_name=chroma_collection_name,
        embedding_function=benchmark_utils.RandomEmbeddingFunction(dim),
    )
    load_files_chroma(chroma_client, documents, embeddings)

    qdrant_batch_times = []
    chroma_batch_times = []

    series_list = []
    for bs in batch_sizes:
        query_embeddings = np.random.random((bs, dim)).tolist()

        qdrant_batch = run_qdrant(
            qdrant_client,
            qdrant_collection_name,
            num_trials,
            query_embeddings,
            n_results,
        )
        qdrant_batch_times.append(qdrant_batch)

        chroma_batch = run_chroma(
            chroma_client, num_trials, query_embeddings, n_results
        )
        chroma_batch_times.append(chroma_batch)

    print("Batch sizes:", batch_sizes)
    print("Qdrant batch times:", qdrant_batch_times)
    print("Chroma batch times:", chroma_batch_times)

    graph_qps(
        batch_sizes,
        qdrant_batch_times,
        chroma_batch_times,
    )


def graph_qps(batch_sizes, qdrant_batch_times, chroma_batch_times):
    qdrant_qps = [batch_sizes[i] / t for i, t in enumerate(qdrant_batch_times)]
    chroma_qps = [batch_sizes[i] / t for i, t in enumerate(chroma_batch_times)]

    series_list = [
        {"label": "Qdrant", "values": qdrant_qps},
        {"label": "Chroma", "values": chroma_qps},
    ]

    benchmark_utils.plot_bar_results(
        x_values=batch_sizes,
        series_list=series_list,
        x_label="Batch size",
        y_label="Queries per second (s)",
        filename=f"chroma_vs_qdrant_batch_size",
    )


def graph_per_query_latency(batch_sizes, qdrant_batch_times, chroma_batch_times):
    qdrant_latencies = [t / batch_sizes[i] for i, t in enumerate(qdrant_batch_times)]
    chroma_latencies = [t / batch_sizes[i] for i, t in enumerate(chroma_batch_times)]

    series_list = [
        {"label": "Qdrant", "values": qdrant_latencies},
        {"label": "Chroma", "values": chroma_latencies},
    ]

    benchmark_utils.plot_bar_results(
        x_values=batch_sizes,
        series_list=series_list,
        x_label="Batch size",
        y_label="Per-query latency (s)",
        filename=f"chroma_vs_qdrant_batch_size_per_query_latency",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--c4-dir", type=str, default="/home/luis/c4/realnewslike")
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--n-results", type=int, default=1)
    args = parser.parse_args()

    np.random.seed(42)
    batch_sizes = [1, 4, 8, 16, 32]

    run(
        "cosine",
        args.num_trials,
        batch_sizes,
        args.n_results,
        args.c4_dir,
    )
