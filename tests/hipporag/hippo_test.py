from collections import defaultdict
import re
import sys
import os
import time

sys.path.append(os.environ["WORKSPACE_DIR"])
from data.dataloader import DataLoader

from algorithms.hipporag.baseline.hipporag import HippoRAG, HippoRAGWrapper

# batch_sizes = [1, 2, 4, 8, 16, 32, 64]


class HippoRAGLoader(DataLoader):
    def post_process(self, batch):
        return [b for b in batch["question"]]


dataloader = HippoRAGLoader(
    dataset_name="sentence-transformers/eli5",
    split="train[:70000]",
    seed=42,
    trust_remote_code=True,
    default_batch=1,
)
dataloader.set_interval(1)


hr = HippoRAGWrapper()

trial = 8
batch_sizes = [64]
total_completion_tokens = 0
total_time = 0

for batch_size in batch_sizes:
    dataloader.set_batch_size(new_batch_size=batch_size)
    for i in range(trial):
        batch = next(dataloader)
        start = time.monotonic()
        batch_results = []
        for query in batch:
            print("--------------------------")
            print(query)
            r = hr(query=query)
            batch_results.append(r)
        end = time.monotonic()
        for r in batch_results:
            total_completion_tokens += r[1].get("completion_tokens")
        elapsed = end - start
        total_time += elapsed

print("-------------------------")
print("Total completion tokens:", total_completion_tokens)
print("Total time:", total_time)
print("Average time per token:", total_time / total_completion_tokens)
print("Average time per query:", total_time / (trial * batch_size))
print("Average tokens per query:", total_completion_tokens / (trial * batch_size))
print("Average tokens per second:", total_completion_tokens / total_time)
