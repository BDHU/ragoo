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

def plot_line_results(x_values, series_list, title, x_label, y_label, filename, figsize=(8, 5)):
    plt.figure(figsize=figsize)
    for series in series_list:
        plt.plot(x_values, series["values"], marker="o", linestyle="-", label=series["label"])
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.show()

def plot_bar_results(x_values, series_list, title, x_label, y_label, filename, figsize=(8, 5)):
    plt.figure(figsize=figsize)

    num_series = len(series_list)
    bar_width = 0.4
    x_indices = np.arange(len(x_values))

    for i, series in enumerate(series_list):
        plt.bar(x_indices + (i - (num_series - 1) / 2) * bar_width,
                series["values"], width=bar_width, label=series["label"])

    plt.xticks(x_indices, x_values)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.legend()
    plt.grid(axis="y")
    plt.savefig(filename)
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
