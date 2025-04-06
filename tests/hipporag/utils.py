import re
import sys
import os
import argparse

sys.path.append(os.environ["WORKSPACE_DIR"])

from tests.benchmarks.benchmark_utils import plot_line_results
from data.dataloader import DataLoader


class HippoRAGLoader(DataLoader):
    def post_process(self, batch):
        return [b for b in batch["question"]]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32],
        help="Batch Sizes",
    )
    parser.add_argument(
        "--hipporag",
        type=float,
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--ragoo",
        type=float,
        nargs="+",
        required=True,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    dataloader = HippoRAGLoader(
        dataset_name="sentence-transformers/eli5",
        split="train[:70000]",
        seed=42,
        trust_remote_code=True,
        default_batch=1,
    )

    plot_line_results(
        x_values=args.batch_sizes,
        series_list=[
            {"label": "HippoRAG", "values": args.hipporag_throughput},
            {"label": "RAGOO", "values": args.ragoo_throughput},
        ],
        x_label="Batch Size",
        y_label="Time (s)",
        filename="hipporag",
    )
