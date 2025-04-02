import argparse
import os
import sys
from collections import defaultdict

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever
from tests.benchmarks import benchmark_utils
from data.dataloader import DataLoader


def run(documents, queries, batch_sizes, num_trials, dim=768):
    ids = [f"doc_{i}" for i in range(len(documents))]
    batched_client = ChromaRetriever(
        collection_name=f"chromadb_batched",
        embedding_function=benchmark_utils.RandomEmbeddingFunction(dim=dim),
    )
    batched_client.add(
        ids=ids,
        documents=documents,
    )
    sequential_client = ChromaRetriever(
        collection_name=f"chromadb_sequential",
        embedding_function=benchmark_utils.RandomEmbeddingFunction(dim=dim),
    )
    sequential_client.add(
        ids=ids,
        documents=documents,
    )

    batch_times = defaultdict(list)
    sequential_times = defaultdict(list)

    for _ in range(num_trials):
        offset = 0
        for batch_size in batch_sizes:
            curr_queries = queries[offset : offset + batch_size]

            batch_time = benchmark_utils.chromadb_batched_query(
                batched_client, curr_queries, n_results=1
            )[0]
            batch_times[batch_size].append(batch_time)

            sequential_time = benchmark_utils.chromadb_sequential_query(
                sequential_client, curr_queries, n_results=1
            )[0]
            sequential_times[batch_size].append(sequential_time)

            offset += batch_size

    batched_processing_times = [
        sum(batch_times[bs]) / len(batch_times[bs]) for bs in batch_sizes
    ]
    sequential_processing_times = [
        sum(sequential_times[bs]) / len(sequential_times[bs]) for bs in batch_sizes
    ]

    print(
        f"Batch sizes: {batch_sizes}\nBatched Processing Times: {batched_processing_times}\nSequential Processing Times: {sequential_processing_times}"
    )

    benchmark_utils.plot_line_results(
        x_values=batch_sizes,
        series_list=[
            {"label": "Batched Processing", "values": batched_processing_times},
            {"label": "Sequential Processing", "values": sequential_processing_times},
        ],
        x_label="Number of Queries",
        y_label="Processing Time (s)",
        filename="chromadb_sequential_vs_batched_comparison",
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--c4-dir",
        type=str,
        default="/home/luis/c4/realnewslike",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 128, 256],
    )
    parser.add_argument(
        "--num-trials",
        type=int,
        default=3,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    batch_sizes = args.batch_sizes
    num_trials = args.num_trials
    documents = benchmark_utils.load_c4_articles(args.c4_dir, 10000)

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

    queries = dataloader.get_random_batch(batch_size=sum(batch_sizes))
    run(documents, queries, batch_sizes, num_trials)
