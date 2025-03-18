import json
import os
import re
import sys
import grpc
import time

sys.path.append(os.environ["WORKSPACE_DIR"])

from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2
from orchestration import utils
from tests.hipporag import baseline

if __name__ == "__main__":
    regex = r"[^a-zA-Z0-9 '-]"

    channel = grpc.insecure_channel(f"localhost:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)

    batch_sizes = baseline.batch_sizes
    for batch_size in batch_sizes:
        baseline.dataloader.set_batch_size(new_batch_size=batch_size)
        queries = baseline.dataloader.get_random_batch(batch_size=batch_size)
        for query in queries:
            print("Query:", query)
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
                    {"args": [0.25], "kwargs": {}},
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

        time.sleep(max(batch_size, 20))

    request_metrics = json.loads(
        stub.GetRequestMetrics(scheduler_pb2.Request(payload="")).payload
    )
    print(request_metrics)
