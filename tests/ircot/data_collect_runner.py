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


def _send_query(stub, query: str, req_id: int) -> str:
    response = stub.RunRAG(
        scheduler_pb2.Request(
            payload=json.dumps(
                {
                    "query": query,
                    "parameters": [
                        {
                            "args": [],
                            "kwargs": {"n_results": 6, "include": ["documents"]},
                        },
                        {"args": [query, req_id], "kwargs": {}},
                        {"args": [], "kwargs": {}},
                        {"args": [req_id], "kwargs": {}},
                    ],
                }
            )
        )
    )
    return response.payload


def _dump_pipeline_data(stub):
    response = stub.DumpPipelineData(scheduler_pb2.Request(payload=""))
    if response.payload:
        print("Pipeline data dumped successfully")
    else:
        raise Exception("Failed to dump pipeline data")


def _wait_for_batch_completion(
    stub, request_ids: list[str], poll_interval: float = 5.0
) -> tuple[dict, float]:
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

            if metric.get("end_time") is not None:
                completed.add(req_id)

        remaining = len(to_process) - len(completed)
        if remaining == 0:
            break

        if not prev_remaining or prev_remaining >= 2 * remaining:
            print(f"{remaining} requests remaining...")
            prev_remaining = remaining

        time.sleep(poll_interval)


def warmup(stub):
    warmup_id = _send_query(stub=stub, query="This is a sample warmup query", req_id=-1)
    _wait_for_batch_completion(stub, [warmup_id])
    print("Warmup process completed successfully")


def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduler_address", type=str, default="localhost")
    parser.add_argument(
        "--total_queries",
        type=int,
        default=10_000,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parser_args()
    channel = grpc.insecure_channel(f"{args.scheduler_address}:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)
    warmup(stub=stub)
    _dump_pipeline_data(stub)

    dataloader = Loader(
        dataset_name="sentence-transformers/eli5",
        split="train[:70000]",
        seed=42,
        trust_remote_code=True,
        default_batch=1,
    )
    queries = dataloader.get_random_batch(batch_size=args.total_queries)

    request_ids = []
    try:
        for query in queries:
            request_id = _send_query(stub=stub, query=query, req_id=request_id)
            request_ids.append(request_id)
    except KeyboardInterrupt:
        print("Keyboard interrupt detected. Exiting gracefully...")
    finally:
        if request_ids:
            _wait_for_batch_completion(stub, request_ids)
            _dump_pipeline_data(stub)
