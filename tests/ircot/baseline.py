import re
import sys
import os


sys.path.append(os.environ["WORKSPACE_DIR"])

from data.dataloader import DataLoader, load_c4_articles
from tests.benchmarks.benchmark_utils import plot_line_results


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


sub = lambda text: re.sub(r"[^a-zA-Z0-9 '-,.]", "", text)
passages = load_c4_articles(
    "/home/luis/c4/realnewslike", max_articles=200, processing=sub
)
batch_sizes = [1, 2, 4, 8, 16, 32]

if __name__ == "__main__":
    ircot_execution_time = [
        2.7104857973754406,
        3.2645961195230484,
        8.323896922171116,
        16.416442677378654,
        32.36527752876282,
    ]
    ragoo_ircot_execution_time = [
        0.46700113266706467,
        0.8013049438595772,
        1.6449768841266632,
        3.242861110717058,
        5.975591115653515,
    ]
    ragoo_orchestrated_ircot_execution_time = [
        1.9969227723777294,
        1.8326672203838825,
        2.4023754969239235,
        3.578836612403393,
        5.835761219263077,
    ]

    plot_line_results(
        title="IRCoT Execution Time Comparsion",
        x_values=batch_sizes,
        series_list=[
            {"label": "IRCoT", "values": ircot_execution_time},
            {"label": "IRCoT (RAGOO)", "values": ragoo_ircot_execution_time},
            {
                "label": "Orchestrated IRCoT (RAGOO)",
                "values": ragoo_orchestrated_ircot_execution_time,
            },
        ],
        x_label="Batch Size",
        y_label="Execution Time (seconds)",
        filename="IRCoT_Execution_Time_Comparison.png",
    )
