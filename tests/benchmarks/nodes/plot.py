import sys
import os
import argparse


sys.path.append(os.environ["WORKSPACE_DIR"])

from tests.benchmarks.benchmark_utils import plot_line_results
from tests.benchmarks.nodes.runner import batch_sizes

def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark Nodes."
    )
    parser.add_argument(
        "--single",
        type=float,
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--multi",
        type=float,
        nargs="+",
        required=True,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    plot_line_results(
        x_values=batch_sizes,
        series_list=[
            {"label": "Single-Node", "values": args.ircot},
            {"label": "Multi-Node", "values": args.ragoo},
        ],
        x_label="Batch Size",
        y_label="Processing Time (s)",
        filename="nodes",
    )
