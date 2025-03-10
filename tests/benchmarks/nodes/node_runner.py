import json
import os
import sys
import time
import grpc

sys.path.append(os.environ["WORKSPACE_DIR"])

import tests.benchmarks.benchmark_utils as benchmark_utils
from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2
from orchestration import utils

if __name__ == "__main__":
    batches = [2, 4, 8, 16, 32, 64]
    articles = benchmark_utils.load_c4_articles(
        "/home/luis/c4/realnewslike", sum(batches)
    )

    scheduler_ip = "localhost"
    channel = grpc.insecure_channel(f"{scheduler_ip}:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)

    for batch in batches:
        for index in range(batch):
            params = {
                "query": articles[index],
                "parameters": [
                    {
                        "args": [],
                        "kwargs": {"n_results": 3},
                    },
                    {
                        "args": [],
                        "kwargs": {"template": "Here is the retrieve context: {}."},
                    },
                    {"args": [], "kwargs": {"use_tqdm": False}},
                ],
            }
            stub.RunRAG(scheduler_pb2.Request(payload=json.dumps(params)))
        time.sleep(min(batch, 20))

    request_metrics = json.loads(
        stub.GetRequestMetrics(scheduler_pb2.Request(payload="")).payload
    )
    print(request_metrics)
