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


def _send_query(stub, query: str, slo: int) -> str:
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
                    "slo_latency": slo,
                }
            )
        )
    )
    return response.payload

def _wait_for_process_requests(
    stub,
    num_requests: int,
    poll_interval: float = 3,
):
    start = time.monotonic()
    """This function waits for a given number of requests to be processed."""
    while True:
        print("still waiting...")
        metrics = json.loads(
            stub.GetSchedulerStatus(scheduler_pb2.Request(payload="")).payload
        )

        num_processed_requests = metrics["num_processed_req"]
        if num_processed_requests >= num_requests:
            end = time.monotonic()
            duration = end - start
            print(f"Processed {num_processed_requests} requests.")
            return metrics, duration
        print(f"Processed {num_processed_requests} requests so far...")

        time.sleep(poll_interval)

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
        print("still waiting...")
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
    print('Starting warmup process...')
    warmup_id = _send_query(stub=stub, query="This is a sample warmup query", slo=5000)
    # _wait_for_batch_completion(stub, [warmup_id])
    _wait_for_process_requests(stub, 1)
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
    
    num_reqs_per_second = 64
    dataloader.set_interval(1/num_reqs_per_second)
    dataloader.set_batch_size(1)
    warmup_num = num_reqs_per_second * 6
    total_reqs = 1000 + warmup_num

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
            request_id = _send_query(stub, query, slo=6)
            query_id += 1
            request_ids.append(request_id)
            send_time = time.monotonic()  # Record the time the request was sent
            print(f"Sent query: {query} at time: {send_time}")
        # _, batch_time = _wait_for_batch_completion(stub, request_ids)
        if query_id >= total_reqs:
            break
    
    _, batch_time = _wait_for_process_requests(stub, query_id-1)
    print(f"Experiment took {time.monotonic() - experiment_start_time:.2f}s")
    # get number of tokens
    metadata = stub.GetSchedulerStatus(scheduler_pb2.Request(payload=""))
    metadata = json.loads(metadata.payload)
    print(metadata)
    # print(f"Tokens/s: {metadata['total_completion_tokens'] / batch_time:.2f}")
    # print(f"Seconds/token: {batch_time / metadata['total_completion_tokens']:.2f}")