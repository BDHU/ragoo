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
from tests.benchmarks.benchmark_utils import plot_line_results

if __name__ == "__main__":
    regex = r"[^a-zA-Z0-9 '-]"

    channel = grpc.insecure_channel(f"localhost:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)

    batch_sizes = baseline.batch_sizes
    for batch_size in batch_sizes:
        baseline.dataloader.set_batch_size(new_batch_size=batch_size)
        queries = baseline.dataloader.get_random_batch(batch_size=batch_size)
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
                    {"args": [0.5], "kwargs": {}},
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

        time.sleep(batch_size + 20)

    request_metrics = json.loads(
        stub.GetRequestMetrics(scheduler_pb2.Request(payload="")).payload
    )
    print(request_metrics)

    sorted_requests = sorted(request_metrics.items(), key=lambda x: int(x[0]))
    batch_total_times = []
    current_index = 0

    for batch_size in batch_sizes:
        batch_items = sorted_requests[current_index: current_index + batch_size]
        
        start_times = [metrics["start_time"] for _, metrics in batch_items]
        end_times = [metrics["end_time"] for _, metrics in batch_items]
        
        batch_time = max(end_times) - min(start_times)
        batch_total_times.append(batch_time)
        
        current_index += batch_size

    print("Batch Sizes:", batch_sizes)
    print("Batch Total Processing Times:", batch_total_times)

    plot_line_results(
        x_values=batch_sizes,
        series_list=[{"label": "Batch Total Time (s)", "values": batch_total_times}],
        title="HippoRAG Latency (RAGOO)",
        x_label="Batch Size",
        y_label="Total Time (s)",
        filename="batch_total_time.png",
    )
