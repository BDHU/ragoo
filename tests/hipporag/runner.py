import argparse
import json
import os
import sys
import time
import grpc

sys.path.append(os.environ["WORKSPACE_DIR"])

from data.dataloader import DataLoader
from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2
from orchestration import utils


class Loader(DataLoader):
    def post_process(self, batch):
        return [b for b in batch["question"]]


def _send_query(stub, query: str) -> str:
    regex = r"[^a-zA-Z0-9 '-,.]"
    response = stub.RunRAG(
        scheduler_pb2.Request(
            payload=json.dumps(
                {
                    "query": query,
                    "parameters": [
                        {
                            "args": [regex, ""],
                            "kwargs": {},
                        },
                        {
                            "args": [
                                "Retrieve the key noun phrases of the following question: {}"
                            ],
                            "kwargs": {},
                        },
                        {"args": [], "kwargs": {}},
                        {"args": [], "kwargs": {}},
                        {"args": [0.75], "kwargs": {}},
                        {"args": [], "kwargs": {}},
                        {"args": [], "kwargs": {}},
                        {"args": [5], "kwargs": {}},
                        {"args": ["Passage: {}"], "kwargs": {}},
                        {"args": ["\n\n"], "kwargs": {}},
                        {"args": ["\n\nQuery: {}"], "kwargs": {}},
                        {"args": [query], "kwargs": {}},
                        {"args": ["\n\nAnswer:"], "kwargs": {}},
                        {"args": [], "kwargs": {}},
                    ],
                }
            )
        )
    )
    return response.payload


def _wait_for_batch_completion(
    stub, request_ids: list[str], poll_interval: float = 2
) -> tuple[dict, float]:
    batch_start_time = float("inf")
    batch_end_time = float("-inf")

    to_process = set(request_ids)
    completed = set()
    prev_remaining = None

    if len(to_process) == 1:
        print(f"\nWaiting for batch ID: {next(iter(to_process))}")
    else:
        print(f"\nWaiting for {len(to_process)} batch IDs")

    while True:
        metrics = json.loads(
            stub.GetRequestMetrics(scheduler_pb2.Request(payload="")).payload
        )

        for req_id in to_process - completed:
            metric = metrics.get(req_id)
            if not metric:
                continue

            if metric.get("start_time") is not None:
                batch_start_time = min(batch_start_time, metric["start_time"])

            if metric.get("end_time") is not None:
                batch_end_time = max(batch_end_time, metric["end_time"])
                completed.add(req_id)

        remaining = len(to_process) - len(completed)
        if remaining == 0:
            duration = batch_end_time - batch_start_time
            print(f"Batch complete. Duration: {duration:.2f}s")
            return metrics, duration

        if not prev_remaining or prev_remaining >= 2 * remaining:
            print(f"{remaining} requests remaining...")
            prev_remaining = remaining

        time.sleep(poll_interval)


def warmup(stub):
    warmup_id = _send_query(stub=stub, query="This is a sample warmup query")
    _wait_for_batch_completion(stub, [warmup_id])
    print("Warmup process completed successfully")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduler_address", type=str, default="localhost")
    parser.add_argument("--num_trials", type=int, default=1)
    args = parser.parse_args()

    batch_sizes = [1, 2, 4, 8, 16, 32, 64]
    total_queries = sum(batch_sizes) * args.num_trials
    all_batch_times = {size: [] for size in batch_sizes}

    dataloader = Loader(
        dataset_name="sentence-transformers/eli5",
        split="train[:70000]",
        seed=42,
        trust_remote_code=True,
        default_batch=1,
    )

    queries = dataloader.get_random_batch(batch_size=total_queries)

    channel = grpc.insecure_channel(f"{args.scheduler_address}:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)
    warmup(stub=stub)

    query_index = 0
    for trial in range(args.num_trials):
        print(f"Trial {trial + 1}/{args.num_trials}")
        for index, batch_size in enumerate(batch_sizes):
            request_ids = []
            for query in queries[query_index : query_index + batch_size]:
                request_id = _send_query(stub=stub, query=query)
                request_ids.append(request_id)

            _, batch_time = _wait_for_batch_completion(stub, request_ids)
            all_batch_times[len(request_ids)].append(batch_time)
            query_index += batch_size

    avg_batch_times = {
        size: sum(times) / len(times) for size, times in all_batch_times.items()
    }

    print("Batch sizes:", batch_sizes)
    print("Average batch times:", [avg_batch_times[size] for size in batch_sizes])
