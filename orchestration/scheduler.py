import json
import grpc
from typing import Tuple
from queue import Queue
from concurrent import futures
from protos import scheduler_pb2_grpc, node_pb2_grpc, node_pb2
import sys
import time
import utils
import random


class SchedulerFront(scheduler_pb2_grpc.SchedulerServicer):
    def __init__(self):
        self.request_queue = Queue()
        self.id_to_servers = {}
        self.num_requests = 0

    def RegisterServer(self, request, context):
        node_info = json.loads(request.payload)
        node_id = node_info["node_id"]
        server_address = node_info["server_address"]

        if node_id not in self.id_to_servers:
            self.id_to_servers[node_id] = []

        self.id_to_servers[node_id].append(server_address)
        return node_pb2.Response(payload="")

    def RunRAG(self, request, context):
        self.num_requests += 1
        request_info = json.loads(request.payload)
        request_info["request_id"] = self.num_requests
        self.request_queue.put(request_info)
        return node_pb2.Response(payload="")

    def RecvResponse(self, request, context):
        response = json.loads(request.payload)
        self.request_queue.put(response)
        return node_pb2.Response(payload="")

    def return_requests(self):
        requests = []
        while not self.request_queue.empty():
            requests.append(self.request_queue.get())
        return requests


class Scheduler:
    def __init__(self):
        self.server, self.scheduler_frontend = launch_server()
        self.computation_graph = utils.load_node_config(sys.argv[1])

        self.mode = sys.argv[2]
        num_servers = int(sys.argv[3])

        while (
            sum(len(v) for v in self.scheduler_frontend.id_to_servers.values())
            < num_servers
        ):
            time.sleep(1)

        self.id_to_stage = {}
        self.id_to_parameters = {}

    def run_scheduler(self):
        while True:
            requests = self.scheduler_frontend.return_requests()
            for request in requests:
                request_id = request["request_id"]
                if request_id not in self.id_to_stage:
                    self.id_to_stage[request_id] = -1
                    self.id_to_parameters[request_id] = request

                self.id_to_stage[request_id] += 1
                pipeline_stage = self.id_to_stage[request_id]
                self.process(
                    request,
                    None if pipeline_stage == 0 else request["output"],
                    parameters=self.id_to_stage[request_id][pipeline_stage],
                    operation=self.computation_graph[pipeline_stage],
                )

    def format(self, prev, parameters, operation):
        return json.dumps(
            {
                "func_module": operation.get("func_module"),
                "func_name": operation.get("func_name"),
                "args": ([prev] + parameters["args"])
                if prev is not None
                else parameters["args"],
                "kwargs": parameters["kwargs"],
            }
        )

    def process(self, prev, parameters, operation):
        for address in self.get_addresses(operation["calling_obj_id"]):
            with grpc.insecure_channel(address) as channel:
                stub = node_pb2_grpc.NodeStub(channel)
                request_payload = self.format(prev, parameters, operation)
                stub.RecvRequest(node_pb2.Request(payload=request_payload))

    def get_addresses(self, node_id) -> list:
        if self.mode == "replication":
            return [random.choice(self.scheduler_frontend.id_to_servers[node_id])]
        elif self.mode == "partitioning":
            return self.scheduler_frontend.id_to_servers[node_id]


def launch_server() -> Tuple[grpc.Server, SchedulerFront]:
    scheduler_server = SchedulerFront()
    server = start_server(scheduler_server)
    print(f"Scheduler server started on port {utils.SCHEDULER_PORT}")
    return server, scheduler_server


def start_server(scheduler_server):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    scheduler_pb2_grpc.add_SchedulerServicer_to_server(scheduler_server, server)
    server.add_insecure_port(f"[::]:{utils.SCHEDULER_PORT}")
    server.start()
    return server


if __name__ == "__main__":
    scheduler = Scheduler()
    scheduler.run_scheduler()
