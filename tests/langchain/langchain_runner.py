import json
import os
import re
import sys
import grpc
import time

sys.path.append(os.environ["WORKSPACE_DIR"])

from orchestration.protos import scheduler_pb2_grpc, scheduler_pb2
from orchestration import utils
from data.dataloader import DataLoader

from langchain_core.prompts import ChatPromptTemplate

class SelfCorrectLoader(DataLoader):
    def post_process(self, batch):
        return [b for b in batch['question']]

def _send_query(stub, query: str, slo: int) -> str:
    response = stub.RunRAG(
        scheduler_pb2.Request(
            payload=json.dumps(
                {
                    "query": query,
                    "parameters": [
                        {"args": [], "kwargs": {}}, # questions = augmenter.process_inputs(questions)
                        {"args": [], "kwargs": {}}, # langchain_chroma.invoke(states=questions)
                        {"args": [], "kwargs": {}},    # grader_prompts = augmenter.make_grader_prompt(states=chroma_outputs)
                        {"args": [], "kwargs": {}},     # grader_outputs = llm.batch(states=grader_prompts)
                        {"args": [], "kwargs": {}},   # queries_to_improve = augmenter.extract_grader_output(grader_outputs)
                        {"args": [], "kwargs": {}},   # transformed_prompts = augmenter.make_transform_query_prompt(states=queries_to_improve)
                        {"args": [], "kwargs": {}},   # better_query_stats = transform_llm.transform_query(states=transformed_prompts)
                        {"args": [], "kwargs": {}},   # web_results = web_search_tool.search(states=better_query_stats)
                        {"args": [], "kwargs": {}},   # docs = augmenter.update_docs_with_web_search(states=web_results)
                        {"args": [], "kwargs": {}},   # final_prompt = augmenter.make_final_gen_prompt(states=docs)
                        {"args": [], "kwargs": {}},   # output = gen_llm.generate(states=final_prompt)
                    ],
                    "slo_latency": slo,
                }
            )
        )
    )
    return response.payload

def _wait_for_process_requests(
    stub,
    num_requests: int,
    poll_interval: float = 3,
):
    start = time.monotonic()
    """This function waits for a given number of requests to be processed."""
    while True:
        print("still waiting...")
        metrics = json.loads(
            stub.GetSchedulerStatus(scheduler_pb2.Request(payload="")).payload
        )

        num_processed_requests = metrics["num_processed_req"]
        if num_processed_requests >= num_requests:
            end = time.monotonic()
            duration = end - start
            print(f"Processed {num_processed_requests} requests.")
            return metrics, duration
        print(f"Processed {num_processed_requests} requests so far...")

        time.sleep(poll_interval)

def _wait_for_batch_completion(
    stub, request_ids: list[str], poll_interval: float = 3
) -> tuple[dict, float]:
    batch_start_time = float("inf")
    batch_end_time = float("-inf")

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

            if metric.get("start_time") is not None:
                batch_start_time = min(batch_start_time, metric["start_time"])

            if metric.get("end_time") is not None:
                batch_end_time = max(batch_end_time, metric["end_time"])
                completed.add(req_id)

        remaining = len(to_process) - len(completed)
        if remaining == 0:
            duration = batch_end_time - batch_start_time
            print(f"Batch complete. Duration: {duration:.2f}s")
            return metrics, duration

        if not prev_remaining or prev_remaining >= 2 * remaining:
            print(f"{remaining} requests remaining...")
            prev_remaining = remaining

        time.sleep(poll_interval)

def warmup(stub):
    print('Starting warmup process...')
    warmup_id = _send_query(stub=stub, query="This is a sample warmup query", slo=5000)
    _wait_for_process_requests(stub, 1)
    print("Warmup process completed successfully")

if __name__ == "__main__":
    dataloader = SelfCorrectLoader(dataset_name="sentence-transformers/eli5", split="train[:70000]", seed=42, trust_remote_code=True, default_batch=1)
    channel = grpc.insecure_channel(f"localhost:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)
    
    num_reqs_per_second = 4
    dataloader.set_interval(1/num_reqs_per_second)
    dataloader.set_batch_size(1)
    warmup_num = num_reqs_per_second * 6
    total_reqs = 42 + warmup_num
    
    warmup(stub)
    
    query_index = 0
    request_ids = []
    experiment_start_time = time.monotonic()
    query_id = 0
    for b_id, batch in enumerate(dataloader):
        # query = batch[0]
        for query in batch:
            request_id = _send_query(stub, query, slo=9)
            query_id += 1
            request_ids.append(request_id)
            send_time = time.monotonic()  # Record the time the request was sent
            print(f"Sent query: {query} with {query_id} at time: {send_time}")
        if query_id >= total_reqs:
            break
    print(f"Sent {len(request_ids)} requests")
    # _, batch_time = _wait_for_batch_completion(stub, request_ids)
    _wait_for_process_requests(stub, query_id-1)
    print(f"Experiment took {time.monotonic() - experiment_start_time:.2f}s")
    # get number of tokens
    metadata = stub.GetSchedulerStatus(scheduler_pb2.Request(payload=""))
    metadata = json.loads(metadata.payload)
    print(metadata)
