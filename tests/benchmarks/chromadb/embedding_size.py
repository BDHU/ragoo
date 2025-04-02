import argparse
import os
import sys
from collections import defaultdict

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever
from tests.benchmarks import benchmark_utils
from data.dataloader import DataLoader


def run(embedding_sizes, documents, queries, num_trials):
    batch_times = defaultdict(list)
    sequential_times = defaultdict(list)

    ids = [str(i) for i in range(len(documents))]
    for embedding_size in embedding_sizes:
        batch_client = ChromaRetriever(
            collection_name=f"chromadb_batched_{embedding_size}",
            embedding_function=benchmark_utils.RandomEmbeddingFunction(
                dim=embedding_size
            ),
        )
        batch_client.add(
            ids=ids,
            documents=documents,
        )
        sequential_client = ChromaRetriever(
            collection_name=f"chromadb_sequential_{embedding_size}",
            embedding_function=benchmark_utils.RandomEmbeddingFunction(
                dim=embedding_size
            ),
        )
        sequential_client.add(
            ids=ids,
            documents=documents,
        )

        for _ in range(num_trials):
            batch_time = benchmark_utils.chromadb_batched_query(
                sequential_client, queries, n_results=1
            )[0] / len(queries)

            batch_times[embedding_size].append(batch_time)

            sequential_time = benchmark_utils.chromadb_sequential_query(
                sequential_client, queries, n_results=1
            )[0] / len(queries)
            sequential_times[embedding_size].append(sequential_time)

        batch_client.cleanup()
        sequential_client.cleanup()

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
        x_values=embedding_sizes,
        series_list=[
            {"label": "Batched Processing", "values": batched_processing_times},
            {"label": "Sequential Processing", "values": sequential_processing_times},
        ],
        x_label="Embedding Size",
        y_label="Processing Time (s)",
        filename="chromadb_embedding_size",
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
    parser.add_argument("--start", type=int, default=64, help="Start embedding size")
    parser.add_argument("--end", type=int, default=4096, help="End embedding size")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    embedding_sizes = []
    size = args.start
    while size <= args.end:
        embedding_sizes.append(size)
        size *= 2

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

    num_trials = args.num_trials
    queries = dataloader.get_random_batch(batch_size=args.batch_size * num_trials)
    documents = benchmark_utils.load_c4_articles(args.c4_dir, 10_000)

    run(embedding_sizes, documents, queries, num_trials)
