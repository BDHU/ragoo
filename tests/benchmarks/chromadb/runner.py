import csv
import random
import subprocess
import sys
import os

sys.path.append(os.environ["WORKSPACE_DIR"])
from tests.benchmarks import benchmark_utils


def parse_series_csv(file_path):
    groups = {}
    file_sizes = set()

    with open(file_path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue

            processing_type, n_results, proc_time, document_count, distance = row
            n_results = int(n_results)
            proc_time = float(proc_time)
            document_count = int(document_count)

            key = (processing_type, n_results, distance)
            if key not in groups:
                groups[key] = {}
            groups[key][document_count] = proc_time
            file_sizes.add(document_count)

    sorted_file_sizes = sorted(file_sizes)
    series_list = []

    for (processing_type, n_results, distance), times in groups.items():
        values = [times.get(fs, None) for fs in sorted_file_sizes]
        label = f"{processing_type.capitalize()} Processing (n={n_results}, {distance})"
        series_list.append({"label": label, "values": values})

    return sorted_file_sizes, series_list


def plot():
    x_values, series_list = parse_series_csv("results.csv")

    cosine_series = [s for s in series_list if "cosine" in s["label"].lower()]
    l2_series = [s for s in series_list if "l2" in s["label"].lower()]

    if cosine_series:
        benchmark_utils.plot_line_results(
            x_values=x_values,
            series_list=cosine_series,
            x_label="Number of Documents",
            y_label="Processing Time (s)",
            filename="chromadb_num_files_cosine",
        )

    if l2_series:
        benchmark_utils.plot_line_results(
            x_values=x_values,
            series_list=l2_series,
            x_label="Number of Documents",
            y_label="Processing Time (s)",
            filename="chromadb_num_files_l2",
        )


def main():
    num_files_list = [5_000, 10_000, 20_000, 40_000, 80_000]
    random.shuffle(num_files_list)
    for num_files in num_files_list:
        print(f"\nRunning num_files.py with --num-files {num_files} ...")
        process = subprocess.run(
            [sys.executable, "num_files.py", "--num-files", str(num_files)],
            check=True,
            stdout=sys.stdout,
            stderr=sys.stderr,
            text=True,
        )
        print(f"Finished running with {num_files} files.\n")

        if process.returncode != 0:
            raise RuntimeError(f"Error occurred: {process.stderr}")


if __name__ == "__main__":
    main()
    plot()
