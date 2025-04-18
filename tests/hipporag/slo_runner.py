import argparse
import json
import os
import sys
import grpc
import time

sys.path.append(os.environ["WORKSPACE_DIR"])

from data.dataloader import DataLoader
from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2
from orchestration import utils

NUM_DROPS = 0
NUM_SLO_VIOLATIONS = 0


class Loader(DataLoader):
    def post_process(self, batch):
        return [b for b in batch["question"]]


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
    global NUM_DROPS, NUM_SLO_VIOLATIONS
    drops_in_this_batch = 0
    slo_violations_in_this_batch = 0

    batch_start_time = float("inf")
    batch_end_time = float("-inf")

    to_process = set(request_ids)
    completed = set()
    prev_remaining = None

    print(f"\nWaiting for {len(to_process)} batch IDs")

    while True:
        all_metrics = json.loads(
            stub.GetRequestMetrics(scheduler_pb2.Request(payload="")).payload
        )
        metadata = json.loads(
            stub.GetSchedulerStatus(scheduler_pb2.Request(payload="")).payload
        )

        difference_in_drops = metadata["num_dropped_req"] - NUM_DROPS
        drops_in_this_batch += difference_in_drops
        NUM_DROPS += difference_in_drops
        
        difference_in_slo_violations = metadata["num_slo_violations"] - NUM_SLO_VIOLATIONS
        slo_violations_in_this_batch += difference_in_slo_violations
        NUM_SLO_VIOLATIONS += difference_in_slo_violations

        metrics = all_metrics["times"]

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
        if remaining == drops_in_this_batch:
            duration = batch_end_time - batch_start_time
            print(f"Batch complete. Duration: {duration:.2f}s")
            return slo_violations_in_this_batch

        if not prev_remaining or prev_remaining >= 2 * remaining:
            print(f"{remaining} requests remaining...")
            prev_remaining = remaining

        time.sleep(poll_interval)


def warmup(stub):
    warmup_id = _send_query(stub=stub, query="This is a sample warmup query")
    _wait_for_batch_completion(stub, [warmup_id])
    print("Warmup process completed successfully")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_queries", type=int, default=160)
    parser.add_argument("--scheduler_address", type=str, default="localhost")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    channel = grpc.insecure_channel(f"{args.scheduler_address}:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)

    warmup(stub=stub)

    dataloader = Loader(
        dataset_name="sentence-transformers/eli5",
        split="train[:70000]",
        seed=42,
        trust_remote_code=True,
        default_batch=1,
    )

    dataloader.set_interval(1)
    dataloader.set_batch_size(32)

    metadatas = []
    request_ids = []
    query_id = 0

    try:
        for b_id, batch in enumerate(dataloader):
            batch_request_ids = []

            for query in batch:
                request_id = _send_query(stub, query)
                batch_request_ids.append(request_id)
                query_id += 1
                send_time = time.monotonic()
                print(f"Sent query: {query} at time: {send_time}")

            request_ids.extend(batch_request_ids)
            metadata = _wait_for_batch_completion(stub, request_ids)
            metadatas.append(metadata)
            print("SLO violations per batch:", metadata)
            request_ids.clear()

            if args.max_queries and query_id >= args.max_queries:
                print(f"Max queries reached: {args.max_queries}")
                break

    except KeyboardInterrupt:
        print("Keyboard interrupt detected. Exiting gracefully...")
        print("Metadatas:", metadatas)

    finally:
        if request_ids:
            metadata = _wait_for_batch_completion(stub, request_ids)
            metadatas.append(metadata)

    print("All queries processed.\nMetadatas:", metadatas)
