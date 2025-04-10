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
    sequential_processing_time = 0

    for _ in range(num_trials):
        batch_time = benchmark_utils.chroma_batched_query(
            client, n_results=n_results, query_embeddings=queries
        )[0]
        batched_processing_time += batch_time

        sequential_time = benchmark_utils.chroma_sequential_query(
            client, n_results=n_results, query_embeddings=queries
        )[0]
        sequential_processing_time += sequential_time

    return batched_processing_time / num_trials, sequential_processing_time / num_trials


def run_qdrant(client, collection_name, num_trials, queries, n_results):
    batched_processing_time = 0
    sequential_processing_time = 0

    batched_queries = [
        SearchRequest(vector=v, limit=n_results, with_payload=True) for v in queries
    ]
    for _ in range(num_trials):
        batch_time = benchmark_utils.qdrant_batched_query(
            client, collection_name, batched_queries
        )[0]
        batched_processing_time += batch_time

        sequential_time = benchmark_utils.qdrant_sequential_query(
            client, collection_name, queries, n_results
        )[0]
        sequential_processing_time += sequential_time

    return batched_processing_time / num_trials, sequential_processing_time / num_trials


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


def run(distance, num_trials, num_queries, embedding_sizes, n_results, c4_dir):
    qdrant_client = QdrantRetriever(host="localhost", prefer_grpc=True, timeout=None)
    qdrant_collection_name = f"qdrant_embedding_size"
    chroma_collection_name = f"chroma_embedding_size"

    documents = load_c4_articles(c4_dir, 40_000, processing=lambda doc: {"text": doc})

    qdrant_batch_times = []
    chroma_batch_times = []
    qdrant_seq_times = []
    chroma_seq_times = []

    series_list = []
    for i, es in enumerate(embedding_sizes):
        random_ef = benchmark_utils.RandomEmbeddingFunction(es)
        if i == 0:
            chroma_client = ChromaRetriever(
                collection_name=chroma_collection_name,
                embedding_function=random_ef,
            )
        else:
            chroma_client.recreate_collection(chroma_collection_name, random_ef)

        reset_collection_qdrant(qdrant_client, qdrant_collection_name, es, distance)

        embeddings = np.random.random((len(documents), es)).tolist()

        load_files_chroma(chroma_client, documents, embeddings)
        load_files_qdrant(qdrant_client, qdrant_collection_name, documents, embeddings)

        query_embeddings = np.random.random((num_queries, es)).tolist()

        qdrant_batch, qdrant_seq = run_qdrant(
            qdrant_client,
            qdrant_collection_name,
            num_trials,
            query_embeddings,
            n_results,
        )
        qdrant_batch_times.append(qdrant_batch)
        qdrant_seq_times.append(qdrant_seq)

        chroma_batch, chroma_seq = run_chroma(
            chroma_client, num_trials, query_embeddings, n_results
        )
        chroma_batch_times.append(chroma_batch)
        chroma_seq_times.append(chroma_seq)

        chroma_client.cleanup()

    series_list = [
        {"label": "Qdrant (Batched)", "values": qdrant_batch_times},
        {"label": "Chroma (Batched)", "values": chroma_batch_times},
        {"label": "Qdrant (Sequential)", "values": qdrant_seq_times},
        {"label": "Chroma (Sequential)", "values": chroma_seq_times},
    ]

    benchmark_utils.plot_bar_results(
        x_values=embedding_sizes,
        series_list=series_list,
        x_label="Embedding size",
        y_label="Time (s)",
        filename=f"results_embedding_sizes_{distance}.png",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--c4-dir", type=str, default="/home/luis/c4/realnewslike")
    parser.add_argument("--num-trials", type=int, default=3)
    parser.add_argument("--num-queries", type=int, default=32)
    parser.add_argument("--n-results", type=int, default=5)
    parser.add_argument(
        "--distance", type=str, default="cosine", choices=["cosine", "l2"]
    )
    args = parser.parse_args()

    np.random.seed(42)
    embedding_sizes = [64, 128, 256, 512, 1024]

    run(
        args.distance,
        args.num_trials,
        args.num_queries,
        embedding_sizes,
        args.n_results,
        args.c4_dir,
    )
