import re
import sys
import os


sys.path.append(os.environ["WORKSPACE_DIR"])

from data.dataloader import DataLoader


class HippoRAGLoader(DataLoader):
    def post_process(self, batch):
        return [re.sub(r"[^a-zA-Z0-9 ']", "", b) for b in batch["question"]]


dataloader = HippoRAGLoader(
    dataset_name="sentence-transformers/eli5",
    split="train[:70000]",
    seed=42,
    trust_remote_code=True,
    default_batch=1,
)

batch_sizes = [1, 2, 4, 8, 16]
