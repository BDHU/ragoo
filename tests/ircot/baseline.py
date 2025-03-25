import re
import sys
import os


sys.path.append(os.environ["WORKSPACE_DIR"])

from tests.benchmarks.benchmark_utils import plot_line_results
from data.dataloader import DataLoader, load_c4_articles


class IRCoTLoader(DataLoader):
    def post_process(self, batch):
        return [re.sub(r"[^a-zA-Z0-9 '-,.]", "", b) for b in batch["question"]]


dataloader = IRCoTLoader(
    dataset_name="sentence-transformers/eli5",
    split="train[:70000]",
    seed=42,
    trust_remote_code=True,
    default_batch=1,
)


length = 50
passages = load_c4_articles(
    "/home/luis/c4/realnewslike",
    max_articles=200,
    processing=lambda s: s[:length] if len(s) > length else s,
)

batch_sizes = [1, 2, 4, 8, 16, 32]

if __name__ == "__main__":
    ircot_throughput = [
        16.314257667638575,
        18.353870151934213,
        20.98718590572616,
        21.054581414962755,
        21.466045981668284,
        21.724980202346405,
    ]
    # [
    #     4.61949410662055,
    #     4.782471407204866,
    #     5.145276457071304,
    #     5.822478737682104,
    #     7.057556629180908,
    #     9.818234097212553,
    # ]
    
    ragoo_ircot_throughput = [
        44.34,
        47.14,
        48.32,
        46.96,
        48.13,
        48.37,
    ]
    # ragoo_orchestrated_ircot_execution_time = [
    #     1.9969227723777294,
    #     1.8326672203838825,
    #     2.4023754969239235,
    #     3.578836612403393,
    #     5.835761219263077,
    # ]

    plot_line_results(
        title="IRCoT Throughput Comparison",
        x_values=batch_sizes,
        series_list=[
            {"label": "IRCoT", "values": ircot_throughput},
            {"label": "IRCoT (RAGOO)", "values": ragoo_ircot_throughput},
            # {
            #     "label": "Orchestrated IRCoT (RAGOO)",
            #     "values": ragoo_orchestrated_ircot_throughput,
            # },
        ],
        x_label="Batch Size",
        y_label="Tokens per Second",
        filename="IRCoT_Throughput_Comparison.png",
    )
