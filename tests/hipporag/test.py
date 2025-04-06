from collections import defaultdict
import re
import sys
import os
import time

sys.path.append(os.environ["WORKSPACE_DIR"])
from data.dataloader import DataLoader

from algorithms.hipporag.baseline.hipporag import HippoRAG

batch_sizes = [1, 2, 4, 8, 16, 32, 64]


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

times = []

queries = dataloader.get_random_batch(batch_size=sum(batch_sizes) * 2)
query_index = 0

queries = [query for query in queries if "die" not in query.lower()]
hr = HippoRAG()
for index, batch_size in enumerate(batch_sizes):
    start = time.monotonic()
    for query in queries[query_index : query_index + batch_size]:
        hr(query)
    end = time.monotonic()
    times.append(end - start)
    query_index += batch_size

print("Batch sizes:", batch_sizes)
print("Times:", times)
