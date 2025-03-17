import json
import os
import re
import sys
import grpc

sys.path.append(os.environ["WORKSPACE_DIR"])

from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2
from orchestration import utils

if __name__ == "__main__":
    regex = r"[^a-zA-Z0-9 '-]"
    channel = grpc.insecure_channel(f"localhost:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)

    queries = []
    for query in queries:
        params = {
            "query": query,
            "parameters": [
                {
                    "args": [regex, ""],
                    "kwargs": {},
                },
                {
                    "args": [
                        "Retrieve the key noun phrases of the following question: {}"
                    ],
                    "kwargs": {},
                },
                {"args": [], "kwargs": {}},
                {"args": [], "kwargs": {}},
                {"args": [], "kwargs": {}},
                {"args": [5], "kwargs": {}},
                {"args": ["Passage: {}"], "kwargs": {}},
                {"args": ["\n\n"], "kwargs": {}},
                {"args": ["\n\nQuery: {}"], "kwargs": {}},
                {"args": [re.sub(regex, "", query)], "kwargs": {}},
                {"args": ["\n\nAnswer:"], "kwargs": {}},
                {"args": [], "kwargs": {}},
            ],
        }

        stub.RunRAG(scheduler_pb2.Request(payload=json.dumps(params)))
