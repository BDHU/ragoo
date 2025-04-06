import argparse
from collections import defaultdict
import os
import sys

import numpy as np


sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever
from tests.benchmarks import benchmark_utils
from data.dataloader import DataLoader


def load_files(iterator, num_of_files, client, dim):
    file_count = 0
    batch_size = 40000
    for start in range(0, num_of_files, batch_size):
        current_batch_size = min(batch_size, num_of_files - start)
        documents = [next(iterator) for _ in range(current_batch_size)]
        ids = [str(file_count + i) for i in range(current_batch_size)]
        client.add(ids=ids, documents=documents)
        file_count += current_batch_size

    warmup(client, dim)


def warmup(client, dim, num_queries=16):
    queries = np.random.rand(num_queries, dim).tolist()
    client.collection.query(query_embeddings=queries, n_results=1)


def run(distance, num_trials, n_results, num_queries, c4_dir, dataloader, dim=768):
    num_files = [5_000, 10_000, 20_000, 40_000, 80_000]

    times = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for trial in range(num_trials):
        queries = dataloader.get_random_batch(batch_size=num_queries)
        c4 = benchmark_utils.iter_c4_articles(c4_dir)

        for doc_count in num_files:
            client = ChromaRetriever(
                collection_name=f"chroma_{distance}_{trial}",
                embedding_function=benchmark_utils.RandomEmbeddingFunction(dim=768),
                metadata={"hnsw:space": distance},
            )
            load_files(c4, doc_count, client, dim)

            for n in n_results:
                batch_time = benchmark_utils.chroma_batched_query(
                    client, query_texts=queries, n_results=n
                )[0]
                times[doc_count][n]["batched"].append(batch_time)

                sequential_time = benchmark_utils.chroma_sequential_query(
                    client, query_texts=queries, n_results=n
                )[0]
                times[doc_count][n]["sequential"].append(sequential_time)

            client.cleanup()

    series_list = []
    for n in n_results:
        batched_processing_times = []
        sequential_processing_times = []

        for doc_count in num_files:
            batch_times = times[doc_count][n]["batched"]
            seq_times = times[doc_count][n]["sequential"]
            batched_processing_times.append(sum(batch_times) / len(batch_times))
            sequential_processing_times.append(sum(seq_times) / len(seq_times))

        series_list.append(
            {
                "label": f"Sequential Processing (n={n})",
                "values": sequential_processing_times,
            }
        )
        series_list.append(
            {
                "label": f"Batched Processing (n={n})",
                "values": batched_processing_times,
            }
        )

    benchmark_utils.plot_line_results(
        x_values=num_files,
        series_list=series_list,
        x_label="Number of Documents",
        y_label="Time (s)",
        filename=f"chroma_{distance}",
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
    parser.add_argument("--num-queries", type=int, default=32)
    parser.add_argument("--n-results", type=int, nargs="+", default=[5, 10])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    np.random.seed(42)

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
            distance,
            args.num_trials,
            args.n_results,
            args.num_queries,
            args.c4_dir,
            dataloader,
        )
