import json
import os
import sys
import grpc

sys.path.append(os.environ["WORKSPACE_DIR"])

from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2


if __name__ == "__main__":
    scheduler_port = "50054"
    params = [
        {
            "args": ["In what country was Lost Gravity manufactured?"],
            "kwargs": {"n_results": 2},
        },
        {"args": [], "kwargs": {"template": "Here is the retrieve context: {}."}},
        {"args": [], "kwargs": {}},
    ]

    channel = grpc.insecure_channel("localhost:50054")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)
    response = stub.RunRAG(scheduler_pb2.Request(payload=json.dumps(params)))
