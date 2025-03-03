import time
from matplotlib import pyplot as plt


def timer_decorator(func):
    def wrapper(*args, **kwargs):
        start_time = time.monotonic()
        result = func(*args, **kwargs)
        end_time = time.monotonic()
        return end_time - start_time, result
    return wrapper

def plot_results(x_values, series_list, title, x_label, y_label, filename, figsize=(8, 5)):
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
