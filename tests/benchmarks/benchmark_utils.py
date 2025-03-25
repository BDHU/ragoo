import gzip
import json
import os
import time
from matplotlib import pyplot as plt
import numpy as np


def timer_decorator(func):
    def wrapper(*args, **kwargs):
        start_time = time.monotonic()
        result = func(*args, **kwargs)
        end_time = time.monotonic()
        return end_time - start_time, result

    return wrapper


# Plotting


def plot_line_results(
    x_values, series_list, title, x_label, y_label, filename, figsize=(8, 5)
):
    plt.figure(figsize=figsize)
    for series in series_list:
        plt.plot(
            x_values,
            series["values"],
            marker="o",
            linestyle="-",
            linewidth=2,
            markersize=6,
            label=series["label"],
        )
    plt.title(title, fontsize=16, fontweight="bold")
    plt.xlabel(x_label, fontsize=14)
    plt.ylabel(y_label, fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()


def plot_bar_results(
    x_values, series_list, title, x_label, y_label, filename, figsize=(8, 5)
):
    plt.figure(figsize=figsize)
    num_series = len(series_list)
    x_indices = np.arange(len(x_values))
    bar_width = 0.8 / num_series
    for i, series in enumerate(series_list):
        positions = x_indices - 0.4 + i * bar_width + bar_width / 2
        plt.bar(positions, series["values"], width=bar_width, label=series["label"])
    plt.xticks(x_indices, x_values, fontsize=12)
    plt.title(title, fontsize=16, fontweight="bold")
    plt.xlabel(x_label, fontsize=14)
    plt.ylabel(y_label, fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(axis="y", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()


# Load C4 Articles


def load_c4_articles(c4_dir, max_articles):
    articles = []
    c4_files = [
        os.path.join(c4_dir, fname)
        for fname in os.listdir(c4_dir)
        if fname.endswith(".json.gz")
    ]

    for fpath in c4_files:
        with gzip.open(fpath, mode="rt", encoding="utf-8") as fin:
            for line in fin:
                try:
                    data = json.loads(line)
                    text = data.get("text", "").strip()
                    if text:
                        articles.append(text)
                        if max_articles and len(articles) >= max_articles:
                            return articles
                except json.JSONDecodeError:
                    continue
    return articles


def iter_c4_articles(c4_dir):
    c4_files = sorted(
        [
            os.path.join(c4_dir, fname)
            for fname in os.listdir(c4_dir)
            if fname.endswith(".json.gz")
        ]
    )
    for fpath in c4_files:
        with gzip.open(fpath, mode="rt", encoding="utf-8") as fin:
            for line in fin:
                try:
                    data = json.loads(line)
                    text = data.get("text", "").strip()
                    if text:
                        yield text
                except json.JSONDecodeError:
                    continue


# Retrieval


class RandomEmbeddingFunction:
    def __init__(self, dim):
        self.dim = dim
        np.random.seed(42)

    def __call__(self, input):
        return [np.random.rand(self.dim).tolist() for _ in input]


# ChromaDB
@timer_decorator
def batched_query(client, queries, n_results):
    client.query(query_texts=queries, n_results=n_results).get()


@timer_decorator
def unbatched_query(client, queries, n_results):
    for qt in queries:
        client.query(query_texts=[qt], n_results=n_results).get()


# Qdrant
@timer_decorator
def qdrant_batched_query(retriever, collection_name, requests):
    return retriever.client.search_batch(
        collection_name=collection_name, requests=requests
    )


@timer_decorator
def qdrant_unbatched_query(retriever, collection_name, query_vectors, n_results):
    results = []
    for vector in query_vectors:
        result = retriever.client.search(
            collection_name=collection_name,
            query_vector=list(vector),
            limit=n_results,
            with_payload=True,
        )
        results.append(result)
    return results
