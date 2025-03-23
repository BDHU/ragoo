import sys
import os
import time

sys.path.append(os.environ["WORKSPACE_DIR"])

import baseline
from algorithms.ircot.ircot import IRCoT
from tests.benchmarks.benchmark_utils import plot_line_results


ircot = IRCoT()
ircot.add_docs(documents=baseline.passages)


batch_times = []
batch_sizes = baseline.batch_sizes
count = 0
for batch_size in batch_sizes:
    baseline.dataloader.set_batch_size(new_batch_size=batch_size)
    queries = baseline.dataloader.get_random_batch(batch_size=batch_size)
    start = time.monotonic()
    for query in queries:
        result = ircot(query=query, request_id=count)
        print("Result:", result)
        count += 1
    end = time.monotonic()
    batch_times.append(end - start)
    print("========================")

print(f"Batch Sizes: {batch_sizes}\nBatch Total Processing Times: {batch_times}")

plot_line_results(
    x_values=batch_sizes,
    series_list=[{"label": "Batch Total Time (s)", "values": batch_times}],
    title="IRCoT Latency (Our Version)",
    x_label="Batch Size",
    y_label="Total Time (s)",
    filename="ragoo_ircot_batch_latency.png",
)
