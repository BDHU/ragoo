import gzip
import json
import os
import random
import time
from matplotlib import pyplot as plt
import numpy as np
import matplotlib


def timer_decorator(func):
    def wrapper(*args, **kwargs):
        start_time = time.monotonic()
        result = func(*args, **kwargs)
        end_time = time.monotonic()
        return end_time - start_time, result

    return wrapper


# Plotting
marker_styles = [
    "o",
    "x",
    "s",
    "D",
    "^",
    "v",
    "<",
    ">",
    "*",
    "P",
    "H",
]

color_list = [
    "tab:red",
    "navy",
    "teal",
    "k",
    "orange",
    "lightsteelblue",
    "tab:olive",
    "tab:cyan",
    "royalblue",
    "brown",
]


def set_size(width, fraction=1):
    # Width of figure (in pts)
    fig_width_pt = width * fraction

    # Convert from pt to inches
    inches_per_pt = 1 / 72.27

    # Golden ratio to set aesthetic figure height
    # https://disq.us/p/2940ij3
    golden_ratio = (5**0.5 - 1) / 2

    # Figure width in inches
    fig_width_in = fig_width_pt * inches_per_pt
    # Figure height in inches
    fig_height_in = fig_width_in * golden_ratio

    fig_dim = (fig_width_in, fig_height_in)

    return fig_dim


def plot_helper():
    plt.style.use("seaborn-v0_8-whitegrid")
    matplotlib.rcParams["text.latex.preamble"] = r"\usepackage{sfmath} \boldmath"
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["font.family"] = "Times New Roman"
    plt.rc("axes", linewidth=2.5)


def plot_line_results(x_values, series_list, x_label, y_label, filename):
    print("Plotting line results with series_list:", series_list)
    plot_helper()

    fig, ax1 = plt.subplots(
        1,
        1,
        sharey=True,
        gridspec_kw={"wspace": 0.1, "hspace": 0.0},
        figsize=set_size(505.81),
    )

    for idx, series in enumerate(series_list):
        color = color_list[idx % len(color_list)]
        marker = marker_styles[idx % len(marker_styles)]
        ax1.plot(
            x_values,
            series["values"],
            marker=marker,
            linestyle="-",
            linewidth=2,
            markersize=6,
            label=series["label"],
            color=color,
        )

    ax1.set_xlabel(x_label, fontsize=14)
    ax1.set_ylabel(y_label, fontsize=14)
    ax1.tick_params(axis="both", labelsize=14)
    if len(series_list) > 1:
        ax1.legend(fontsize=14, frameon=True, facecolor=(1, 1, 1, 0.5))

    ax1.grid(True, which="both", linestyle="--", linewidth=0.5)

    fig.savefig(filename, dpi=300)
    if not filename.lower().endswith(".pdf"):
        pdf_filename = filename.rsplit(".", 1)[0] + ".pdf"
        fig.savefig(pdf_filename, dpi=300)


def plot_bar_results(
    x_values, series_list, x_label, y_label, filename, label_on_top=False
):
    print("Plotting bar results with series_list:", series_list)
    plot_helper()
    random.shuffle(color_list)
    fig, ax1 = plt.subplots(1, 1, figsize=set_size(505.81))

    num_series = len(series_list)
    x_indices = np.arange(len(x_values))
    bar_width = 0.8 / num_series

    for i, series in enumerate(series_list):
        positions = x_indices - 0.4 + i * bar_width + bar_width / 2
        color = color_list[i % len(color_list)]
        ax1.bar(
            positions,
            series["values"],
            width=bar_width,
            label=series["label"],
            color=color,
        )

    ax1.set_xticks(x_indices)
    ax1.set_xticklabels(x_values, fontsize=14)
    ax1.set_xlabel(x_label, fontsize=14)
    ax1.set_ylabel(y_label, fontsize=14)

    if len(series_list) > 1:
        if label_on_top:
            ax1.legend(
                fontsize=12,
                frameon=True,
                facecolor=(1, 1, 1, 0.5),
                loc="upper center",
                bbox_to_anchor=(0.5, 1.15),
                columnspacing=0.5,
                ncol=len(series_list) 
            )
        else:
            ax1.legend(fontsize=14, frameon=True, facecolor=(1, 1, 1, 0.5))

    ax1.grid(axis="y", linestyle="--", linewidth=0.5)

    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    if not filename.lower().endswith(".pdf"):
        pdf_filename = filename.rsplit(".", 1)[0] + ".pdf"
        fig.savefig(pdf_filename, dpi=300)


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


# Chroma
@timer_decorator
def chroma_batched_query(client, n_results, query_texts=None, query_embeddings=None):
    if query_embeddings is not None:
        return client.query(
            query_embeddings=query_embeddings, n_results=n_results
        ).get()
    return client.query(query_texts=query_texts, n_results=n_results).get()


@timer_decorator
def chroma_sequential_query(client, n_results, query_texts=None, query_embeddings=None):
    results = []
    if query_embeddings is not None:
        for vector in query_embeddings:
            results.append(
                client.query(query_embeddings=[vector], n_results=n_results).get()
            )
    else:
        for qt in query_texts:
            results.append(client.query(query_texts=[qt], n_results=n_results).get())
    return results


# Qdrant
@timer_decorator
def qdrant_batched_query(retriever, collection_name, requests):
    return retriever.client.search_batch(
        collection_name=collection_name, requests=requests
    )


@timer_decorator
def qdrant_sequential_query(retriever, collection_name, query_vectors, n_results):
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
