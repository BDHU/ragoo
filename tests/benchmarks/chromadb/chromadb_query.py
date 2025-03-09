import argparse
import os
import sys
import chromadb.utils.embedding_functions as embedding_functions
import numpy as np
import gc

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import ChromaRetriever
from tests.benchmarks import benchmark_utils

# Initialize embedding function
google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
    api_key=os.environ["GOOGLE_KEY"]
)

def truncate_text(text: str, max_bytes=9900) -> str:
    """Truncate text to avoid exceeding ChromaDB limits"""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    truncated = encoded[:max_bytes]
    return truncated.decode("utf-8", "ignore").encode("utf-8")[:max_bytes].decode("utf-8")

@benchmark_utils.timer_decorator
def batched_query(client, queries, n_results):
    return client.query(query_texts=queries, n_results=n_results)

@benchmark_utils.timer_decorator
def unbatched_query(client, queries, n_results):
    for qt in queries:
        client.query(query_texts=[qt], n_results=n_results)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--c4_dir",
        type=str,
        default="/home/luis/c4/realnewslike",
        help="Directory containing the C4 dataset files in .json.gz format.",
    )
    parser.add_argument("--batch_size", type=int, default=20000)
    parser.add_argument("--num_trials", type=int, default=200)
    parser.add_argument("--num_queries", type=int, default=200)
    parser.add_argument("--warmup_queries", type=int, default=5, help="Number of warm-up queries")
    parser.add_argument("--hnsw_space", type=str, default="cosine")
    parser.add_argument("--n_results", type=int, nargs="+", default=[5, 50])
    args = parser.parse_args()

    np.random.seed(42)  # Ensures reproducibility

    chroma_client = ChromaRetriever(
        collection_name=f"c4_collection_{args.hnsw_space}",
        embedding_function=google_ef,
        metadata={"hnsw:space": args.hnsw_space},
    )

    x_values = []
    series_results = {}
    for n in args.n_results:
        series_results[(n, "batched")] = []
        series_results[(n, "unbatched")] = []

    query_texts = benchmark_utils.load_c4_articles(args.c4_dir, args.num_queries)
    
    # **Shuffle query texts to avoid order-based optimization bias**

    c4_generator = benchmark_utils.iter_c4_articles(args.c4_dir)
    total_docs_so_far = 0

    while True:
        try:
            docs_buffer = []
            for _ in range(args.batch_size):
                docs_buffer.append(truncate_text(next(c4_generator)))

            total_docs_so_far += len(docs_buffer)
            print(f"Indexed {total_docs_so_far} documents...")

            ids = [
                f"doc_{i}"
                for i in range(total_docs_so_far - len(docs_buffer), total_docs_so_far)
            ]
            chroma_client.add(ids=ids, documents=docs_buffer)
            x_values.append(total_docs_so_far)

            for n in args.n_results:
                np.random.shuffle(query_texts)
                batched_latency = 0.0
                unbatched_latency = 0.0

                print(f"--- Running warm-up queries for n_results={n} ---")
                for _ in range(args.warmup_queries):
                    warmup_vector = np.random.choice(query_texts)
                    chroma_client.query(query_texts=[warmup_vector], n_results=n)

                print(f"--- Running benchmark queries for n_results={n} ---")
                for _ in range(args.num_trials):
                    b_time, _ = batched_query(chroma_client, query_texts, n)
                    batched_latency += b_time
                    ub_time, _ = unbatched_query(chroma_client, query_texts, n)
                    unbatched_latency += ub_time

                batched_latency /= args.num_trials
                unbatched_latency /= args.num_trials
                print(
                    f"Latency (Batched): {batched_latency:.4f}s, Latency (Unbatched): {unbatched_latency:.4f}s"
                )

                series_results[(n, "batched")].append(batched_latency)
                series_results[(n, "unbatched")].append(unbatched_latency)

                gc.collect()

        except Exception as e:
            print(f"An error has occurred: {e}")
            break
        except KeyboardInterrupt:
            print("Control-C detected. Plotting results before exit...")
            break

    series_list = []
    for n in args.n_results:
        series_list.append(
            {
                "label": f"Batched Query (N={n})",
                "values": series_results[(n, "batched")],
            }
        )
        series_list.append(
            {
                "label": f"Unbatched Query (N={n})",
                "values": series_results[(n, "unbatched")],
            }
        )

    print("Series", series_list)

    benchmark_utils.plot_bar_results(
        x_values=x_values,
        series_list=series_list,
        title="ChromaDB Latency vs. Number of Indexed Documents",
        x_label="Number of Documents",
        y_label="Time (seconds)",
        filename="chromadb_latency.png",
    )


if __name__ == "__main__":
    main()
