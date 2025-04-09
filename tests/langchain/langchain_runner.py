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

def _send_query(stub, query: str, req_id: int) -> str:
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
                }
            )
        )
    )
    return response.payload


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


if __name__ == "__main__":
    batch_size = 256
    dataloader = SelfCorrectLoader(dataset_name="sentence-transformers/eli5", split="train[:70000]", seed=42, trust_remote_code=True, default_batch=batch_size)
    dataloader.set_interval(1)
    dataloader.set_batch_size(batch_size)
    
    channel = grpc.insecure_channel(f"localhost:{utils.SCHEDULER_PORT}")
    stub = scheduler_pb2_grpc.SchedulerStub(channel)
    
    query_index = 0
    request_ids = []
    experiment_start_time = time.monotonic()
    query_id = 0
    for b_id, batch in enumerate(dataloader):
        # query = batch[0]
        for query in batch:
            request_id = _send_query(stub, query, req_id=query_id)
            query_id += 1
            request_ids.append(request_id)
            send_time = time.monotonic()  # Record the time the request was sent
            print(f"Sent query: {query} at time: {send_time}")
        # _, batch_time = _wait_for_batch_completion(stub, request_ids)
        
        if b_id >= 2:
            break
    
    _, batch_time = _wait_for_batch_completion(stub, request_ids)
    print(f"Experiment took {time.monotonic() - experiment_start_time:.2f}s")
    # get number of tokens
    metadata = stub.GetSchedulerStatus(scheduler_pb2.Request(payload=""))
    metadata = json.loads(metadata.payload)
    print(metadata)
    print(f"Tokens/s: {metadata['total_completion_tokens'] / batch_time:.2f}")
    print(f"Seconds/token: {batch_time / metadata['total_completion_tokens']:.2f}")