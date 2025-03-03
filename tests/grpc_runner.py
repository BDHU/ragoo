import json
import os
import sys
import time
import grpc

sys.path.append(os.environ["WORKSPACE_DIR"])

# from vllm import SamplingParams
from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2
from orchestration import utils

if __name__ == "__main__":
    # sampling_params = SamplingParams(
    #     temperature=0.7,
    #     top_p=0.95,
    # )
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

    channel = grpc.insecure_channel(f"localhost:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)
    for _ in range(20):
        stub.RunRAG(scheduler_pb2.Request(payload=json.dumps(params)))
        time.sleep(0.2)
