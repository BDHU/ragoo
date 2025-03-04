import json
import os
import sys
import grpc

sys.path.append(os.environ["WORKSPACE_DIR"])

import tests.benchmarks.benchmark_utils as benchmark_utils
from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2
from orchestration import utils

if __name__ == "__main__":
    articles = benchmark_utils.load_c4_articles("/home/luis/c4/realnewslike", 20)
    requests = []
    params = {
        "query": "In what country was Lost Gravity manufactured?",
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

    scheduler_ip = "192.168.0.4"
    channel = grpc.insecure_channel(f"{scheduler_ip}:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)
    for request in [2, 4, 8, 16, 32, 64]:
        for _ in range(request):
            stub.RunRAG(scheduler_pb2.Request(payload=json.dumps(params)))
    request_metrics = stub.GetRequestMetrics(scheduler_pb2.Request(payload=""))
    print(request_metrics)
    