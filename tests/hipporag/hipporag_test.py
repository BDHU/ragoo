import sys
import os
import time

sys.path.append(os.environ["WORKSPACE_DIR"])

import baseline
from algorithms.hipporag.hipporag import HippoRAGAlgorithm
from tests.benchmarks.benchmark_utils import plot_line_results

hr = HippoRAGAlgorithm(docs=baseline.passages, similarity_threshold=0.75)

batch_times = []
batch_sizes = baseline.batch_sizes
for batch_size in batch_sizes:
    baseline.dataloader.set_batch_size(new_batch_size=batch_size)
    queries = baseline.dataloader.get_random_batch(batch_size=batch_size)
    time.sleep(15)
    start = time.monotonic()
    for query in queries:
        result = hr(query=query)
        print("Result:", result)
    end = time.monotonic()
    batch_times.append(end - start)
    print("========================")

print(f"Batch Sizes: {batch_sizes}\nBatch Total Processing Times: {batch_times}")

plot_line_results(
    x_values=batch_sizes,
    series_list=[{"label": "Batch Total Time (s)", "values": batch_times}],
    title="HippoRAG Latency (Our Version)",
    x_label="Batch Size",
    y_label="Total Time (s)",
    filename="our_hr_batch_latency.png",
)
