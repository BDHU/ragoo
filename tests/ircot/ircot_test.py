import sys
import os
import time

sys.path.append(os.environ["WORKSPACE_DIR"])

import baseline
from algorithms.ircot.ircot import IRCoT
from tests.benchmarks.benchmark_utils import plot_line_results

batch_sizes = baseline.batch_sizes
num_trials = 3
avg_tpot = [0.0 for _ in batch_sizes]

ircot = IRCoT()
ircot.add_docs(documents=baseline.passages)

queries = baseline.dataloader.get_random_batch(batch_size=sum(batch_sizes))
offset = 0

tokens = 0
count = 0
for trial in range(num_trials):
    print(f"\nRunning Trial {trial + 1}...")
    for i, batch_size in enumerate(batch_sizes):
        offset = sum(batch_sizes[:i])
        start = time.monotonic()
        for query in queries[offset:offset + batch_size]:
            result = ircot(query=query, request_id=count, verbose=False)
            count += 1
        end = time.monotonic()

        new_tokens = ircot.get_tokens_generated()
        tokens_generated = new_tokens - tokens
        tokens = new_tokens

        throughput = tokens_generated / (end - start)
        avg_tpot[i] += throughput
        print(
            f"Batch size: {batch_size}, Trial Throughput: {throughput:.2f} tokens/sec"
        )
        offset += batch_size

avg_tpot = [t / num_trials for t in avg_tpot]

print(f"\nBatch Sizes: {batch_sizes}")
print(f"Averaged Throughput (tokens/sec): {avg_tpot}")

plot_line_results(
    x_values=batch_sizes,
    series_list=[
        {
            "label": f"{'Avg ' if num_trials > 1 else ''}Throughput (tokens/sec)",
            "values": avg_tpot,
        }
    ],
    title=f"IRCoT Throughput{' (Avg over ' + str(num_trials) + ' Trials)' if num_trials > 1 else ''}",
    x_label="Batch Size",
    y_label="Tokens per Second",
    filename="ragoo_ircot_batch_throughput_avg.png",
)
