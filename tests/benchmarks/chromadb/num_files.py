import argparse
import os
import random
import sys
import csv


sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever
from tests.benchmarks import benchmark_utils
from data.dataloader import DataLoader


def load_files(iterator, num_of_files, client):
    file_count = 0
    batch_size = 40000
    for start in range(0, num_of_files, batch_size):
        current_batch_size = min(batch_size, num_of_files - start)
        documents = [next(iterator) for _ in range(current_batch_size)]
        ids = [str(file_count + i) for i in range(current_batch_size)]
        client.add(ids=ids, documents=documents)
        file_count += current_batch_size

    # Warm-up Query
    benchmark_utils.chromadb_batched_query(
        client, queries=["What is the capital of France?"], n_results=2
    )


def run(
    num_trials: int,
    hnsw_space: str,
    c4_dir: str,
    n_results: list,
    num_queries: int,
    num_files: int,
):
    c4 = benchmark_utils.iter_c4_articles(c4_dir)
    results_rows = []

    for trial in range(num_trials):
        queries = dataloader.get_random_batch(batch_size=num_queries)

        client = ChromaRetriever(
            collection_name=f"chromadb_{hnsw_space}_{trial}",
            embedding_function=benchmark_utils.RandomEmbeddingFunction(dim=768),
            metadata={"hnsw:space": hnsw_space},
        )

        load_files(c4, num_files, client)

        for n in n_results:
            batch_time = benchmark_utils.chromadb_batched_query(
                client, queries, n_results=n
            )[0]
            results_rows.append(
                {
                    "trial": trial,
                    "processing_type": "batched",
                    "n_results": n,
                    "time": batch_time,
                    "num_files": num_files,
                    "hnsw_space": hnsw_space,
                }
            )

            sequential_time = benchmark_utils.chromadb_sequential_query(
                client, queries, n_results=n
            )[0]
            results_rows.append(
                {
                    "trial": trial,
                    "processing_type": "sequential",
                    "n_results": n,
                    "time": sequential_time,
                    "num_files": num_files,
                    "hnsw_space": hnsw_space,
                }
            )

        client.cleanup()

    aggregated = {}
    for row in results_rows:
        key = (
            row["processing_type"],
            row["n_results"],
            row["hnsw_space"],
            row["num_files"],
        )
        if key not in aggregated:
            aggregated[key] = []
        aggregated[key].append(row["time"])

    aggregated_rows = []
    for key, times in aggregated.items():
        processing_type, n_results_val, hnsw_space_val, num_files_val = key
        avg_time = sum(times) / len(times)
        aggregated_rows.append(
            {
                "processing_type": processing_type,
                "n_results": n_results_val,
                "average_time": avg_time,
                "num_files": num_files_val,
                "hnsw_space": hnsw_space_val,
                "num_trials": len(times),
            }
        )

    csv_filename = "results.csv"
    file_exists = os.path.exists(csv_filename)
    with open(csv_filename, "a", newline="") as csvfile:
        fieldnames = [
            "processing_type",
            "n_results",
            "average_time",
            "num_files",
            "hnsw_space",
            "num_trials",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for row in aggregated_rows:
            writer.writerow(row)
    print(f"Aggregated results written to {csv_filename}")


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
    parser.add_argument("--num-files", type=int, default=40000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    class Loader(DataLoader):
        def post_process(self, batch):
            return [b for b in batch["question"]]

    dataloader = Loader(
        dataset_name="sentence-transformers/eli5",
        split="train[:70000]",
        seed=42,
        trust_remote_code=True,
        default_batch=1,
    )

    for distance in ["cosine", "l2"]:
        run(
            args.num_trials,
            distance,
            args.c4_dir,
            args.n_results,
            args.num_queries,
            args.num_files,
        )
