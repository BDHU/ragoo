import sys
import os
import time

sys.path.append(os.environ["WORKSPACE_DIR"])

import baseline
from algorithms.hipporag.hipporag import HippoRAGAlgorithm
from tests.benchmarks.benchmark_utils import plot_line_results

hr = HippoRAGAlgorithm(docs=baseline.passages, similarity_threshold=0.75)

batch_times = []
tokens_per_batch = []
batch_sizes = baseline.batch_sizes
for batch_size in batch_sizes:
    baseline.dataloader.set_batch_size(new_batch_size=batch_size)
    queries = baseline.dataloader.get_random_batch(batch_size=batch_size)
    total_tokens = 0
    start = time.monotonic()
    for query in queries:
        result = hr(query=query).get()[0]
        total_tokens += len(result.outputs[0].token_ids)
    end = time.monotonic()
    elapsed = end - start
    batch_times.append(elapsed)
    tokens_per_batch.append(total_tokens)

# Compute TPOT: Tokens Per Output Time
tpot_values = [tokens / t if t > 0 else 0 for tokens, t in zip(tokens_per_batch, batch_times)]

print(f"Batch Sizes: {batch_sizes}\nTPOT Values: {tpot_values}")

plot_line_results(
    x_values=batch_sizes,
    series_list=[{"label": "TPOT (Tokens Per Output Time)", "values": tpot_values}],
    title="HippoRAG TPOT (Our Version)",
    x_label="Batch Size",
    y_label="Tokens Per Second",
    filename="our_hr_tpot.png",
)
