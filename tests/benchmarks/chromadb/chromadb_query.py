import argparse
import os
import sys
import gc
from collections import defaultdict


sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever
from tests.benchmarks import benchmark_utils
from data.dataloader import DataLoader

file_count = 0


def load_files(iterator, num_of_files, client):
    documents = [next(iterator) for _ in range(num_of_files)]
    ids = [str(i + file_count) for i in range(num_of_files)]
    file_count += num_of_files
    client.add(ids=ids, documents=documents)


def run(
    num_trials: int,
    hnsw_space: str,
    end: int,
    increment: int,
    c4_dir: str,
    n_results: list,
):
    num_files = [*range(increment, end + 1, increment)]
    times = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )

    for trial in range(num_trials):
        c4 = benchmark_utils.iter_c4_articles(c4_dir)
        client = ChromaRetriever(
            collection_name=f"chromadb_{hnsw_space}_{trial}",
            embedding_function=benchmark_utils.RandomEmbeddingFunction(dim=768),
            metadata={"hnsw:space": hnsw_space},
        )

        for _ in len(num_files):
            load_files(c4, increment, client)

            for n in n_results:
                global file_count
                batch_time = benchmark_utils.batched_query(
                    queries=queries, n_results=n
                )[0]
                times[file_count][n]["batched"] = batch_time

                sequential_time = benchmark_utils.sequential_query(
                    queries=queries, n_results=n
                )[0]
                times[file_count][n]["sequential"] = sequential_time

        client.cleanup()

        series_list = []
        for n in n_results:
            batched_processing_times = []
            sequential_processing_times = []

            for file_count in num_files:
                batch_times = times[file_count][n]["batched"]
                seq_times = times[file_count][n]["sequential"]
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
            title=f"chromadb_{hnsw_space}_line",
        )

        benchmark_utils.plot_bar_results(
            x_values=num_files,
            series_list=series_list,
            x_label="Number of Documents",
            y_label="Processing Time (s)",
            title=f"chromadb_{hnsw_space}_bar",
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
        default=40000,
    )
    parser.add_argument(
        "--end",
        type=int,
        default=400000,
    )
    parser.add_argument("--num-queries", type=int, default=64)
    parser.add_argument("--n-results", type=int, nargs="+", default=[5, 10])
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

    queries = dataloader.get_random_batch(batch_size=args.num_queries)
    for distance in ["cosine", "l2"]:
        run(
            args.num_trials,
            distance,
            args.end,
            args.increment,
            args.c4_dir,
            args.n_results,
        )
