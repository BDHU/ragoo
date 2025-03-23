import argparse
import sys
import os

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever
from tests.benchmarks import benchmark_utils
from data.dataloader import load_c4_articles


def main(embedding_sizes, num_embeddings, num_trials, batch_size, c4_dir):
    articles = load_c4_articles(c4_dir, num_embeddings + batch_size)
    queries = articles[:batch_size]

    seq_query_times = []
    batch_query_times = []

    for embedding_size in embedding_sizes:
        print(
            f"\n--- Benchmarking ChromaDB with embedding size {embedding_size} ({num_trials} trials) ---"
        )

        client = ChromaRetriever(
            collection_name=f"chroma_{embedding_size}",
            embedding_function=benchmark_utils.RandomEmbeddingFunction(
                dim=embedding_size
            ),
        )

        client.add(
            ids=[str(i) for i in range(num_embeddings)], documents=articles[batch_size:]
        )

        batched_total = 0.0
        unbatched_total = 0.0

        for trial in range(num_trials):
            print(f"Trial {trial + 1}/{num_trials}")

            query_time, _ = benchmark_utils.unbatched_query(
                client, queries, n_results=5
            )
            batch_query_time, _ = benchmark_utils.batched_query(
                client, queries, n_results=5
            )

            unbatched_total += query_time
            batched_total += batch_query_time

        avg_batched = batched_total / num_trials
        avg_unbatched = unbatched_total / num_trials

        batch_query_times.append(avg_batched)
        seq_query_times.append(avg_unbatched)

        print(
            f"Embedding size {embedding_size}: Batched Query Latency: {avg_batched:.4f}s, "
            f"Unbatched Query Latency: {avg_unbatched:.4f}s"
        )

    return seq_query_times, batch_query_times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark ChromaDB with different embedding sizes and multiple trials."
    )
    parser.add_argument(
        "--c4_dir",
        type=str,
        default="/users/lap3865/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )
    parser.add_argument("--start", type=int, default=64, help="Start embedding size")
    parser.add_argument("--end", type=int, default=8192, help="End embedding size")
    parser.add_argument(
        "--num_vectors", type=int, default=10000, help="Number of vectors to insert"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=20,
        help="Number of trials for averaging query time",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=20,
    )
    args = parser.parse_args()

    embedding_sizes = []
    size = args.start
    while size <= args.end:
        embedding_sizes.append(size)
        size *= 2

    seq_query_times, batch_query_times = main(
        embedding_sizes, args.num_vectors, args.trials, args.batch_size, args.c4_dir
    )

    benchmark_utils.plot_line_results(
        embedding_sizes,
        [
            {"values": seq_query_times, "label": "Sequential Query Latency"},
            {"values": batch_query_times, "label": "Batched Query Latency"},
        ],
        title="ChromaDB: Embedding Size vs. Query Latency",
        x_label="Embedding Size",
        y_label="Latency (seconds)",
        filename="chroma_embedding_size.png",
    )
