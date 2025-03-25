import json
import os
import sys
import time
import grpc

sys.path.append(os.environ["WORKSPACE_DIR"])

from data.dataloader import DataLoader
from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2
from orchestration import utils


def wait_for_batch_completion(stub, poll_interval=1):
    while True:
        metrics = json.loads(
            stub.GetRequestMetrics(scheduler_pb2.Request(payload="")).payload
        )

        batch_done = True
        for batch_id, metric in metrics.items():
            if metric.get("end_time") is None:
                batch_done = False
                break

        if batch_done:
            return metrics

        time.sleep(poll_interval)


class Loader(DataLoader):
    def post_process(self, batch):
        return [b for b in batch["question"]]


if __name__ == "__main__":
    batch_sizes = [1, 2, 4, 8, 16, 32, 64]
    batch_times = []
    total_queries = sum(batch_sizes)

    dataloader = Loader(
        dataset_name="sentence-transformers/eli5",
        split="train[:70000]",
        seed=42,
        trust_remote_code=True,
        default_batch=1,
    )

    queries = dataloader.get_random_batch(batch_size=total_queries)

    scheduler_ip = "localhost"
    channel = grpc.insecure_channel(f"{scheduler_ip}:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)

    count = 0
    for batch_size in batch_sizes:
        for query in queries[count : count + batch_size]:
            params = {
                "query": query,
                "parameters": [
                    {
                        "args": [],
                        "kwargs": {"n_results": 1},
                    },
                    {
                        "args": [],
                        "kwargs": {"n_results": 1},
                    },
                    {
                        "args": [],
                        "kwargs": {"n_results": 1},
                    },
                    {
                        "args": ["What is your opinion on the following passage: {}"],
                        "kwargs": {},
                    },
                    {"args": [], "kwargs": {}},
                ],
            }
            stub.RunRAG(scheduler_pb2.Request(payload=json.dumps(params)))

        request_metrics = wait_for_batch_completion(stub)

        batch_start_time = float("inf")
        batch_end_time = float("-inf")

        for batch_id, metric in request_metrics.items():
            batch_start_time = min(batch_start_time, metric["start_time"])
            batch_end_time = max(batch_end_time, metric["end_time"])

        batch_times.append(batch_end_time - batch_start_time)
        count += batch_size

    print("Batch sizes:", batch_sizes)
    print("Batch times:", batch_times)
