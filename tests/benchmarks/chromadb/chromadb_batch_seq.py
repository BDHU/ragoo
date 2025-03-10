import argparse
import os
import sys
import gc

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever
from tests.benchmarks import benchmark_utils


def main(c4_dir, num_queries, batch_sizes, num_trials):
    documents = benchmark_utils.load_c4_articles(c4_dir, num_queries + max(batch_sizes))
    queries = documents[:num_queries]

    client = ChromaRetriever(
        collection_name="chroma_batch_seq",
        embedding_function=benchmark_utils.RandomEmbeddingFunction(dim=768),
    )
    client.add(
        ids=[f"doc_{i}" for i in range(args.index_size)],
        documents=documents[num_queries:],
    )

    batched_latencies = []
    unbatched_latencies = []

    for batch_size in batch_sizes:
        print(f"\n--- Evaluating with query batch size {batch_size} ---")
        current_queries = queries[:batch_size]
        batched_total = 0.0
        unbatched_total = 0.0

        for _ in range(num_trials):
            batch_time, _ = benchmark_utils.batched_query(client, current_queries, 5)
            batched_total += batch_time

            unbatch_time, _ = benchmark_utils.unbatched_query(
                client, current_queries, 5
            )
            unbatched_total += unbatch_time

        batched_avg = batched_total / num_trials
        unbatched_avg = unbatched_total / num_trials
        batched_latencies.append(batched_avg)
        unbatched_latencies.append(unbatched_avg)

        print(f"Batched latency (batch size {batch_size}): {batched_avg:.4f} s")
        print(f"Unbatched latency (batch size {batch_size}): {unbatched_avg:.4f} s")

    benchmark_utils.plot_line_results(
        x_values=batch_sizes,
        series_list=[
            {"label": "Batched Query", "values": batched_latencies},
            {"label": "Unbatched Query", "values": unbatched_latencies},
        ],
        title="ChromaDB: Batched vs. Unbatched Query Latency",
        x_label="Number of Queries",
        y_label="Latency (seconds)",
        filename="chroma_batched_unbatched_latency.png",
    )

    del client
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--c4_dir",
        type=str,
        default="/users/lap3865/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )
    parser.add_argument(
        "--batch_sizes",
        type=int,
        nargs="+",
        default=[100, 1000, 5000, 15000, 30000],
    )
    parser.add_argument(
        "--num_queries",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--num_trials",
        type=int,
        default=5,
    )
    args = parser.parse_args()
    main(
        c4_dir=args.c4_dir,
        batch_sizes=args.batch_sizes,
        num_queries=args.num_queries,
        num_trials=args.num_trials,
    )
