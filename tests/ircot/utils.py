import re
import sys
import os
import argparse

sys.path.append(os.environ["WORKSPACE_DIR"])

from tests.benchmarks.benchmark_utils import plot_line_results
from data.dataloader import DataLoader


class IRCoTLoader(DataLoader):
    def post_process(self, batch):
        return [re.sub(r"[^a-zA-Z0-9 '-,.]", "", b) for b in batch["question"]]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark IRCoT and RAGOO IRCoT latency."
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64],
        help="Batch sizes (x-axis).",
    )
    parser.add_argument(
        "--ircot-latency",
        type=float,
        nargs="+",
        required=True,
        help="Latency values for IRCoT.",
    )
    parser.add_argument(
        "--ragoo-latency",
        type=float,
        nargs="+",
        required=True,
        help="Latency values for IRCoT (RAGOO).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    dataloader = IRCoTLoader(
        dataset_name="sentence-transformers/eli5",
        split="train[:70000]",
        seed=42,
        trust_remote_code=True,
        default_batch=1,
    )

    plot_line_results(
        title="IRCoT End-to-End Batch Processing Time Comparison",
        x_values=args.batch_sizes,
        series_list=[
            {"label": "IRCoT", "values": args.ircot_latency},
            {"label": "IRCoT (RAGOO)", "values": args.ragoo_latency},
        ],
        x_label="Batch Size",
        y_label="Processing Time (s)",
        filename="IRCoT_Latency_Comparison.png",
    )
