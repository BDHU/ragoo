import argparse
import json
import os
import re
import sys
import time
import grpc

sys.path.append(os.environ["WORKSPACE_DIR"])

from data.dataloader import DataLoader
from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2
from orchestration import utils


class HippoRAGLoader(DataLoader):
    def post_process(self, batch):
        return [re.sub(r"[^a-zA-Z0-9 '-,.]", b, "") for b in batch["question"]]


def _send_query(stub, query: str) -> str:
    response = stub.RunRAG(
        scheduler_pb2.Request(
            payload=json.dumps(
                {
                    "query": query,
                    "parameters": [
                        {"args": [], "kwargs": {}},
                        {"args": [], "kwargs": {}},
                        {"args": [], "kwargs": {}},
                        {"args": [], "kwargs": {}},
                        {"args": [query], "kwargs": {}},
                        {"args": [], "kwargs": {}},
                    ],
                }
            )
        )
    )
    return response.payload


def _wait_for_batch_completion(
    stub, request_ids: list[str], poll_interval: float = 3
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
    parser.add_argument("--num_trials", type=int, default=2)
    args = parser.parse_args()

    # batch_sizes = [1, 2, 4, 8]
    # all_batch_times = {size: [] for size in batch_sizes}

    dataloader = HippoRAGLoader(
        dataset_name="sentence-transformers/eli5",
        split="train[:70000]",
        seed=42,
        trust_remote_code=True,
        default_batch=1,
    )
    
    dataloader.set_interval(1)
    dataloader.set_batch_size(32)

    # queries = dataloader.get_random_batch(batch_size=sum(batch_sizes) * args.num_trials)

    channel = grpc.insecure_channel(f"{args.scheduler_address}:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)
    warmup(stub=stub)

    # query_index = 0
    # for trial in range(args.num_trials):
    #     print(f"Trial {trial + 1}/{args.num_trials}")
    #     for index, batch_size in enumerate(batch_sizes):
    #         request_ids = []
    #         for query in queries[query_index : query_index + batch_size]:
    #             request_id = _send_query(stub=stub, query=query)
    #             request_ids.append(request_id)

    #         _, batch_time = _wait_for_batch_completion(stub, request_ids)
    #         all_batch_times[len(request_ids)].append(batch_time)
    #         query_index += batch_size

    # avg_batch_times = {
    #     size: sum(times) / len(times) for size, times in all_batch_times.items()
    # }

    # print("Batch sizes:", batch_sizes)
    # print("Average batch times:", [avg_batch_times[size] for size in batch_sizes])





    query_index = 0
    request_ids = []
    experiment_start_time = time.monotonic()
    query_id = 0
    for b_id, batch in enumerate(dataloader):
        # query = batch[0]
        for query in batch:
            request_id = _send_query(stub, query)
            query_id += 1
            request_ids.append(request_id)
            send_time = time.monotonic()  # Record the time the request was sent
            print(f"Sent query: {query} at time: {send_time}")
        # _, batch_time = _wait_for_batch_completion(stub, request_ids)
        
        if b_id >= 5:
            break
    
    _, batch_time = _wait_for_batch_completion(stub, request_ids)
    print(f"Experiment took {time.monotonic() - experiment_start_time:.2f}s")
    # get number of tokens
    metadata = stub.GetSchedulerStatus(scheduler_pb2.Request(payload=""))
    metadata = json.loads(metadata.payload)
    print(metadata)
    print(f"Tokens/s: {metadata['total_completion_tokens'] / batch_time:.2f}")
    print(f"Seconds/token: {batch_time / metadata['total_completion_tokens']:.2f}")