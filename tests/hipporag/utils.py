import re
import sys
import os
import argparse

sys.path.append(os.environ["WORKSPACE_DIR"])

from tests.benchmarks.benchmark_utils import plot_line_results
from data.dataloader import DataLoader

sub = lambda text: re.sub(r"[^a-zA-Z0-9 '-,.]", "", text)


class HippoRAGLoader(DataLoader):
    def post_process(self, batch):
        return [sub(b) for b in batch["question"]]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark HippoRAG and RAGOO HippoRAG throughput."
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32],
        help="Batch sizes (x-axis).",
    )
    parser.add_argument(
        "--hipporag-throughput",
        type=float,
        nargs="+",
        required=True,
        help="Throughput values for HippoRAG.",
    )
    parser.add_argument(
        "--ragoo-throughput",
        type=float,
        nargs="+",
        required=True,
        help="Throughput values for HippoRAG (RAGOO).",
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
        title="HippoRAG Throughput Comparison",
        x_values=args.batch_sizes,
        series_list=[
            {"label": "HippoRAG", "values": args.hipporag_throughput},
            {"label": "HippoRAG (RAGOO)", "values": args.ragoo_throughput},
        ],
        x_label="Batch Size",
        y_label="Tokens per Second",
        filename="HippoRAG_Throughput_Comparison.png",
    )
