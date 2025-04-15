import argparse
import os
import sys
import numpy as np

sys.path.append(os.environ["WORKSPACE_DIR"])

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
        current_size = min(batch_size, num_of_files - start)
        client.add(
            ids=[str(file_count + i) for i in range(current_size)],
            documents=documents[start : start + current_size],
            embeddings=embeddings[start : start + current_size],
        )
        file_count += current_size


def load_files_qdrant(client, collection_name, documents, embeddings):
    client.upload_collection(
        collection_name=collection_name,
        vectors=embeddings,
        payload=documents,
        batch_size=512,
    )


def run_chroma(client, queries, n_results):
    processing_time = 0
    for query in queries:
        time = benchmark_utils.chroma_sequential_query(
            client, n_results=n_results, query_embeddings=[query]
        )[0]
        processing_time += time

    return processing_time / len(queries)


def run_qdrant(client, collection_name, queries, n_results):
    processing_time = 0

    for query in queries:
        time = benchmark_utils.qdrant_sequential_query(
            client,
            collection_name,
            [query],
            n_results,
        )[0]
        processing_time += time

    return processing_time / len(queries)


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


def run(distance, doc_counts, n_results, c4_dir, trials, dim=768):
    qdrant_client = QdrantRetriever(host="localhost", prefer_grpc=True, timeout=None)
    qdrant_collection_name = f"qdrant_{distance}"
    reset_collection_qdrant(qdrant_client, qdrant_collection_name, dim, distance)

    random_ef = benchmark_utils.RandomEmbeddingFunction(dim)
    chroma_collection_name = f"chroma_{distance}"
    chroma_client = ChromaRetriever(
        collection_name=chroma_collection_name,
        embedding_function=random_ef,
    )

    documents = load_c4_articles(
        c4_dir, sum(doc_counts), processing=lambda doc: {"text": doc}
    )
    embeddings = np.random.random((len(documents), dim)).tolist()

    qdrant_times = []
    chroma_times = []

    offset = 0
    for doc_count in doc_counts:
        curr_docs = documents[offset : offset + doc_count]
        curr_embeddings = embeddings[offset : offset + doc_count]
        offset += doc_count

        load_files_qdrant(
            qdrant_client, qdrant_collection_name, curr_docs, curr_embeddings
        )
        load_files_chroma(chroma_client, curr_docs, curr_embeddings)

        query_embeddings = np.random.random((trials, dim)).tolist()

        qdrant = run_qdrant(
            qdrant_client,
            qdrant_collection_name,
            query_embeddings,
            n_results,
        )
        qdrant_times.append(qdrant)
        reset_collection_qdrant(qdrant_client, qdrant_collection_name, dim, distance)

        chroma = run_chroma(chroma_client, query_embeddings, n_results)
        chroma_times.append(chroma)

        chroma_client.cleanup()
        chroma_client.recreate_collection(chroma_collection_name, random_ef)

    print("\nDistance:", distance)
    print("Number of documents:", doc_counts)
    print("Qdrant times:", qdrant_times)
    print("Chroma times:", chroma_times)


def graph_results(
    num_of_docs,
    qdrant_l2_times,
    chroma_l2_times,
    qdrant_cosine_times,
    chroma_cosine_times,
):
    series_list = [
        {"label": "Qdrant (L2)", "values": qdrant_l2_times},
        {"label": "Chroma (L2)", "values": chroma_l2_times},
        {"label": "Qdrant (Cosine)", "values": qdrant_cosine_times},
        {"label": "Chroma (Cosine)", "values": chroma_cosine_times},
    ]

    benchmark_utils.plot_bar_results(
        x_values=num_of_docs,
        series_list=series_list,
        x_label="Number of documents",
        y_label="Processing time (s)",
        filename=f"chroma_vs_qdrant_num_of_docs",
    )


def graph_qps(
    num_of_docs,
    qdrant_l2_times,
    chroma_l2_times,
    qdrant_cosine_times,
    chroma_cosine_times,
):
    qdrant_l2_qps = [1 / t for t in qdrant_l2_times]
    chroma_l2_qps = [1 / t for t in chroma_l2_times]
    qdrant_cosine_qps = [1 / t for t in qdrant_cosine_times]
    chroma_cosine_qps = [1 / t for t in chroma_cosine_times]

    series_list = [
        {"label": "Qdrant (L2)", "values": qdrant_l2_qps},
        {"label": "Chroma (L2)", "values": chroma_l2_qps},
        {"label": "Qdrant (Cosine)", "values": qdrant_cosine_qps},
        {"label": "Chroma (Cosine)", "values": chroma_cosine_qps},
    ]

    benchmark_utils.plot_bar_results(
        x_values=num_of_docs,
        series_list=series_list,
        x_label="Number of documents",
        y_label="Queries per second",
        filename=f"chroma_vs_qdrant_num_of_docs_qps",
    )


def graph_per_query_latency(
    num_of_docs,
    qdrant_l2_times,
    chroma_l2_times,
    qdrant_cosine_times,
    chroma_cosine_times,
):
    qdrant_l2_per_query = [time for time in qdrant_l2_times]
    chroma_l2_per_query = [time for time in chroma_l2_times]
    qdrant_cosine_per_query = [time for time in qdrant_cosine_times]
    chroma_cosine_per_query = [time for time in chroma_cosine_times]

    series_list = [
        {"label": "Qdrant (L2)", "values": qdrant_l2_per_query},
        {"label": "Chroma (L2)", "values": chroma_l2_per_query},
        {"label": "Qdrant (Cosine)", "values": qdrant_cosine_per_query},
        {"label": "Chroma (Cosine)", "values": chroma_cosine_per_query},
    ]

    benchmark_utils.plot_bar_results(
        x_values=num_of_docs,
        series_list=series_list,
        x_label="Number of documents",
        y_label="Per-query latency (s)",
        filename=f"chroma_vs_qdrant_num_of_docs_per_query_latency",
        label_on_top=True,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--c4-dir", type=str, default="/home/luis/c4/realnewslike")
    parser.add_argument("--n-results", type=int, default=1)
    parser.add_argument("--number_of_docs", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    np.random.seed(42)
    doc_counts = [5000, 10000, 20000, 40000, 80000]

    for dist in ["cosine", "l2"]:
        run(
            dist,
            doc_counts if args.number_of_docs is None else [args.number_of_docs],
            args.n_results,
            args.c4_dir,
            args.trials,
        )
