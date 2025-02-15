import json
import os
import sys
import grpc

sys.path.append(os.environ["WORKSPACE_DIR"])

from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2
from orchestration import utils

if __name__ == "__main__":
    params = [
        {
            "query": "In what country was Lost Gravity manufactured?",
            "parameters": [
                {
                    "args": [],
                    "kwargs": {"n_results": 1},
                },
                {
                    "args": [],
                    "kwargs": {"template": "Here is the retrieve context: {}."},
                },
                {"args": [], "kwargs": {}},
            ],
        },
        {
            "query": "In which nation was Lost Gravity manufactured?",
            "parameters": [
                {
                    "args": [],
                    "kwargs": {"n_results": 2},
                },
                {
                    "args": [],
                    "kwargs": {"template": "Here is the retrieve context: {}."},
                },
                {"args": [], "kwargs": {}},
            ],
        },
    ]

    channel = grpc.insecure_channel(f"localhost:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)
    for param in params:
        stub.RunRAG(scheduler_pb2.Request(payload=json.dumps(param)))
