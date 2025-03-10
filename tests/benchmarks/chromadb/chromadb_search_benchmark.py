import multiprocessing
import tempfile
import time
import sys, os
import argparse
import json
import random
from pathlib import Path
from urllib.request import urlretrieve

sys.path.append(os.environ["WORKSPACE_DIR"])
import ragoo, tests
from ragoo import ChromaRetriever
from tests.benchmarks.benchmark_utils import plot_line_results

import h5py

import logging

# Set the logging level to ERROR to suppress warnings
logging.getLogger("chromadb").setLevel(logging.ERROR)

max_requests = 65


def sequential_test(client, collection_name, test_vectors, train_vectors, args):
    """Test the sequential search functionality of the client"""
    # collect avg time for each seq size
    seq_sizes = [i for i in range(1, max_requests, 1)]
    seq_latencies = {}
    for seq_size in seq_sizes:
        start = time.monotonic()
        for i in range(args.num_passes):
            for i in range(seq_size):
                vector = [random.uniform(0, 10) for _ in range(args.vector_size)]
                client.query(query_embeddings=vector).get()
        elapsed = time.monotonic() - start
        avg_latency = elapsed / args.num_passes
        seq_latencies[seq_size] = avg_latency
        print(f"Sequence size {seq_size}: {avg_latency:.4f} seconds")
    json.dump(seq_latencies, open("chromadb_seq_latencies.json", "w"))
    return seq_latencies


def batching_test(client, collection_name, test_vectors, train_vectors, args):
    """Test the batching functionality of the client"""
    batch_sizes = [i for i in range(1, max_requests, 1)]
    # collect avg time for each batch size
    batching_latencies = {}
    for batch_size in batch_sizes:
        start = time.monotonic()
        for i in range(args.num_passes):
            client.query(
                query_embeddings=[
                    random.uniform(0, 10) for _ in range(args.vector_size)
                ]
                * batch_size,
                limit=[args.num_results] * args.vector_size,
            ).get()

        elapsed = time.monotonic() - start
        avg_latency = elapsed / args.num_passes
        batching_latencies[batch_size] = avg_latency
        print(f"Batch size {batch_size}: {avg_latency:.4f} seconds")
    json.dump(batching_latencies, open("chromadb_batching_latencies.json", "w"))
    return batching_latencies


parser = argparse.ArgumentParser(description="Qrant Benchmark script")
parser.add_argument(
    "--type",
    type=str,
    help="testing type, default to batching",
    default="batching",
    choices=["batching"],
    required=False,
)
parser.add_argument(
    "--num_passes", type=int, help="number of passes to run", default=5, required=False
)
parser.add_argument(
    "--num_results",
    type=int,
    help="number of results to return",
    default=10,
    required=False,
)
parser.add_argument(
    "--vector_size", type=int, help="vector size", default=25, required=False
)
args = parser.parse_args()


collection_name = "glove-25-angular"


# Load the glove-25-angular dataset from net
# Download the dataset from http://ann-benchmarks.com/glove-25-angular.hdf5 manually
# urlretrieve("http://ann-benchmarks.com/glove-25-angular.hdf5", file_path)
file_path = (
    os.environ["WORKSPACE_DIR"] + "/tests/benchmarks/chromadb/glove-25-angular.hdf5"
)

data = h5py.File(file_path, "r", driver="stdio")
train_vectors = [vector.tolist() for vector in data["train"]]
test_vectors = [vector.tolist() for vector in data["test"]]


def split_into_batches(data, batch_size):
    for i in range(0, len(data), batch_size):
        yield data[i : i + batch_size]


vector_store = ChromaRetriever()
for embeddings_batch, ids_batch in zip(
    split_into_batches(train_vectors, 256),
    split_into_batches([f"id_{i}" for i in range(len(train_vectors))], 256),
):
    vector_store.add(embeddings=embeddings_batch, ids=ids_batch)

if args.type == "batching":
    print("Running batching test")
    seq_latencies = sequential_test(
        vector_store, collection_name, test_vectors, train_vectors, args
    )
    batching_latencies = batching_test(
        vector_store, collection_name, test_vectors, train_vectors, args
    )

    x_values = sorted(seq_latencies.keys())
    plot_line_results(
        x_values=x_values,
        series_list=[
            {
                "label": "Sequential Latency",
                "values": [seq_latencies[x] for x in x_values],
            },
            {
                "label": "Batching Latency",
                "values": [batching_latencies[x] for x in x_values],
            },
        ],
        title="Latency Comparison: Sequential vs Batching (ChromaDB)",
        x_label="Number of Requests / Batch Size",
        y_label="Average Latency (s)",
        filename="chromadb_latency_comparison.png",
        figsize=(10, 6),
    )
