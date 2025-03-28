import sys
import os
import argparse

sys.path.append(os.environ["WORKSPACE_DIR"])

from tests.benchmarks.benchmark_utils import plot_line_results
from data.dataloader import DataLoader


class IRCoTLoader(DataLoader):
    def post_process(self, batch):
        return [b for b in batch["question"]]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark IRCoT and RAGOO IRCoT throughput."
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32],
        help="Batch sizes (x-axis).",
    )
    parser.add_argument(
        "--ircot-throughput",
        type=float,
        nargs="+",
        required=True,
        help="Throughput values for IRCoT.",
    )
    parser.add_argument(
        "--ragoo-throughput",
        type=float,
        nargs="+",
        required=True,
        help="Throughput values for IRCoT (RAGOO).",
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
        title="IRCoT Throughput Comparison",
        x_values=args.batch_sizes,
        series_list=[
            {"label": "IRCoT", "values": args.ircot_throughput},
            {"label": "IRCoT (RAGOO)", "values": args.ragoo_throughput},
        ],
        x_label="Batch Size",
        y_label="Tokens per Second",
        filename="IRCoT_Throughput_Comparison.png",
    )
