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


def _dump_pipeline_data(stub):
    stub.DumpPipelineData(scheduler_pb2.Request(payload=""))


def _wait_for_batch_completion(
    stub, request_ids: list[str], poll_interval: float = 3
) -> tuple[dict, float]:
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
        if remaining == 0:
            duration = batch_end_time - batch_start_time
            print(f"Batch complete. Duration: {duration:.2f}s")
            print(f"Total SLO violations: {slo_violations}")
            return metrics, duration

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
    parser.add_argument("--max_queries", type=int, default=None)
    parser.add_argument("--dump_pipeline_data", default=True)
    parser.add_argument("--scheduler_address", type=str, default="localhost")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    channel = grpc.insecure_channel(f"{args.scheduler_address}:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)

    warmup(stub=stub)
    if args.dump_pipeline_data:
        _dump_pipeline_data(stub)

    dataloader = Loader(
        dataset_name="sentence-transformers/eli5",
        split="train[:70000]",
        seed=42,
        trust_remote_code=True,
        default_batch=1,
    )

    dataloader.set_interval(1)
    dataloader.set_batch_size(32)

    request_ids = []
    total_tokens = 0
    total_time = 0.0
    query_id = 0
    experiment_start_time = time.monotonic()

    try:
        for b_id, batch in enumerate(dataloader):
            batch_request_ids = []

            for query in batch:
                request_id = _send_query(stub, query)
                batch_request_ids.append(request_id)
                query_id += 1
                send_time = time.monotonic()
                print(f"Sent query: {query} at time: {send_time}")

            if args.max_queries and query_id >= args.max_queries:
                print(f"Max queries reached: {args.max_queries}")
                break

            request_ids.extend(batch_request_ids)
            _, batch_time = _wait_for_batch_completion(stub, request_ids)
            request_ids.clear()
            total_time += batch_time
            if args.dump_pipeline_data:
                _dump_pipeline_data(stub)

    except KeyboardInterrupt:
        print("Keyboard interrupt detected. Exiting gracefully...")

    finally:
        if request_ids:
            _wait_for_batch_completion(stub, request_ids)
            if args.dump_pipeline_data:
                _dump_pipeline_data(stub)

        experiment_duration = time.monotonic() - experiment_start_time
        print(f"Experiment took {experiment_duration:.2f}s")

        metadata = stub.GetSchedulerStatus(scheduler_pb2.Request(payload=""))
        metadata = json.loads(metadata.payload)
        total_tokens = metadata["total_completion_tokens"]

        print(f"Total tokens: {total_tokens}")
        print(f"Tokens/s: {total_tokens / total_time:.2f}")
        print(f"Seconds/token: {total_time / total_tokens:.4f}")
