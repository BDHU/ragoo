import json
import grpc
from typing import Tuple
from queue import Queue
from concurrent import futures
from protos import scheduler_pb2_grpc, node_pb2_grpc, node_pb2
import sys
import dill
import time
from collections import defaultdict


class SchedulerFront(scheduler_pb2_grpc.SchedulerServicer):
    def __init__(self):
        super().__init__()
        self.request_queue = Queue()
        self.id_to_servers = defaultdict(list)

    def RegisterServer(self, request, context):
        node_info = json.loads(request.payload)
        self.id_to_servers[node_info["id"]].append(node_info["server_address"])
        return node_pb2.Response(payload="")

    def RunRAG(self, request, context):
        self.request_queue.put(json.loads(request.payload))
        return node_pb2.Response(payload="")

    def return_requests(self):
        requests = []
        while not self.request_queue.empty():
            requests.append(self.request_queue.get())
        return requests


class Scheduler:
    def __init__(self, server_port: str, num_servers: int):
        self.server, self.scheduler_frontend = launch_server(server_port)
        self.computation_graph = dill.loads(sys.stdin.buffer.read())

        # Wait for all servers to register
        while (
            sum(len(v) for v in self.scheduler_frontend.id_to_servers.values())
            < num_servers
        ):
            time.sleep(1)

    def run_scheduler(self):
        while True:
            requests = self.scheduler_frontend.return_requests()
            for request in requests:
                output = self.run_rag(request)
                print("Output:", output)

    def prepare_request(self, prev, operation, parameters):
        return json.dumps(
            {
                "func_module": operation.get("func_module"),
                "func_name": operation.get("func_name"),
                "args": [prev] + parameters["args"]
                if prev is not None
                else parameters["args"],
                "kwargs": parameters["kwargs"],
            }
        )

    def run_rag(self, parameters):
        prev = None
        for index, operation in enumerate(self.computation_graph):
            adresses = self.scheduler_frontend.id_to_servers[
                operation.get("calling_obj_id")
            ]
            for address in adresses:
                with grpc.insecure_channel(address) as channel:
                    stub = node_pb2_grpc.NodeStub(channel)
                    request = self.prepare_request(prev, operation, parameters[index])
                    prev = json.loads(
                        stub.RecvRequest(node_pb2.Request(payload=request)).payload
                    )["result"]
        return prev


def launch_server(server_port: str) -> Tuple[grpc.Server, SchedulerFront]:
    scheduler_server = SchedulerFront()
    server = start_server(scheduler_server, server_port)
    print("Scheduler server started on port", server_port)
    return server, scheduler_server


def start_server(scheduler_server, port: str):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    scheduler_pb2_grpc.add_SchedulerServicer_to_server(scheduler_server, server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    return server


if __name__ == "__main__":
    server_port = int(sys.argv[1])
    num_servers = int(sys.argv[2])
    scheduler = Scheduler(server_port, num_servers)
    scheduler.run_scheduler()
