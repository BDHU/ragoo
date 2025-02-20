import json
import grpc
import sys
import time
import utils
import random
from typing import Tuple
from queue import Queue
from concurrent import futures
from protos import scheduler_pb2_grpc, node_pb2_grpc, node_pb2
from collections import defaultdict

import logging
import os
output_dir = os.environ['WORKSPACE_DIR']
SCHEDULER_LOG_FILENAME = f"{output_dir}/scheduler.log"
if os.path.exists(SCHEDULER_LOG_FILENAME):
    os.remove(SCHEDULER_LOG_FILENAME)
logging.basicConfig(
    filename=SCHEDULER_LOG_FILENAME,
    level=logging.INFO,
    filemode='w',
)

import psutil


class SchedulerFront(scheduler_pb2_grpc.SchedulerServicer):
    def __init__(self):
        logging.info("[SCH] Initializing SchedulerFront...")
        logging.info(sys.argv[2].replace('\\"', '"'))
        self.modes = json.loads(sys.argv[2].replace('\\"', '"'))
        logging.info(f"[SCH] Modes: {self.modes}")
        self.request_queue = Queue()
        logging.info("[SCH] Initializing request queue...")
        self.id_to_servers = {}
        self.partitions = defaultdict(list)
        self.num_requests = 0

    def RegisterServer(self, request, context):
        node_info = json.loads(request.payload)
        node_id = node_info["node_id"]
        server_address = node_info["server_address"]

        if node_id not in self.id_to_servers:
            self.id_to_servers[node_id] = []
        self.id_to_servers[node_id].append(server_address)
        logging.info(f"[SCH] Registered server {node_id} at {server_address}")
        return node_pb2.Response(payload="")

    def RunRAG(self, request, context):
        self.num_requests += 1
        request_info = json.loads(request.payload)
        request_info["request_id"] = self.num_requests
        self.request_queue.put(request_info)
        logging.info(f"[SCH] Received RAG request {self.num_requests}")
        return node_pb2.Response(payload="")

    def RecvResponse(self, request, context):
        response = json.loads(request.payload)
        node_id = response.get("node_id")
        request_id = response.get("request_id")

        logging.info(
            f"[SCH] Received response for request {request_id} from node {node_id}",
        )

        if self.modes[node_id] == utils.MODE_TYPES[1]:
            key = (request_id, node_id)
            self.partitions[key].append(response["output"])
            if len(self.partitions[key]) == len(self.id_to_servers[node_id]):
                response = {
                    "request_id": request_id,
                    "node_id": node_id,
                    "output": str(self.partitions[key]),  # TODO: Add joining logic
                }
                logging.info(f"[SCH] PARTITION JOINED! NEW REQUEST {response}")
                self.request_queue.put(response)
                del self.partitions[key]
        else:
            self.request_queue.put(response)

        return node_pb2.Response(payload="")

    def return_requests(self):
        requests = []
        while not self.request_queue.empty():
            requests.append(self.request_queue.get())
        return requests


class Scheduler:
    def __init__(self):
        logging.info("[SCH] Initializing scheduler...")
        self.server, self.scheduler_frontend = launch_server()
        self.computation_graph = utils.load_node_config(sys.argv[1])
        num_servers = int(sys.argv[3])
        
        logging.info("[SCH] Waiting for all node servers to register...")

        while (
            sum(len(v) for v in self.scheduler_frontend.id_to_servers.values())
            < num_servers
        ):
            time.sleep(1)
        logging.info("[SCH] All node servers have registered...")

        self.id_to_stage = {}
        self.id_to_parameters = {}
        self.id_to_time = {}

    def run(self):
        while True:
            requests = self.scheduler_frontend.return_requests()
            for request in requests:
                logging.info("[SCH] REQUEST:", request)
                request_id = request["request_id"]
                if request_id not in self.id_to_stage:
                    self.id_to_time[request_id] = time.time()
                    self.id_to_stage[request_id] = -1
                    self.id_to_parameters[request_id] = request["parameters"]

                self.id_to_stage[request_id] += 1
                pipeline_stage = self.id_to_stage[request_id]
                if pipeline_stage >= len(self.computation_graph):
                    total_time = time.time() - self.id_to_time[request_id]
                    self.id_to_parameters[request_id] = total_time
                    logging.info(
                        f"[SCH] Finished request {request_id} in {total_time:.3f} seconds. Output: {request.get('output', 'N/A')}",
                    )
                else:
                    self.process(
                        request_id,
                        prev=(
                            request["query"]
                            if pipeline_stage == 0
                            else request.get("output")
                        ),
                        parameters=self.id_to_parameters[request_id][pipeline_stage],
                        operation=self.computation_graph[pipeline_stage],
                    )

    def format(self, request_id, prev, parameters, operation):
        return json.dumps(
            {
                "request_id": request_id,
                "func_module": operation.get("func_module"),
                "func_name": operation.get("func_name"),
                "args": (
                    ([prev] + parameters["args"])
                    if prev is not None
                    else parameters["args"]
                ),
                "kwargs": parameters["kwargs"],
            }
        )

    def process(self, request_id, prev, parameters, operation):
        addresses = self.get_addresses(str(operation["calling_obj_id"]))
        logging.info(
            f"[SCH] Processing stage {self.id_to_stage[request_id]} for request {request_id} on addresses {addresses}",
        )
        for address in addresses:
            with grpc.insecure_channel(address) as channel:
                stub = node_pb2_grpc.NodeStub(channel)
                request_payload = self.format(request_id, prev, parameters, operation)
                stub.RecvRequest(node_pb2.Request(payload=request_payload))
                logging.info(
                    f"[SCH] Sent request to {address} with payload: {request_payload}",
                )

    def get_addresses(self, node_id) -> list:
        servers = self.scheduler_frontend.id_to_servers.get(node_id, [])
        mode = self.scheduler_frontend.modes[node_id]
        if mode == utils.MODE_TYPES[0]:
            return [random.choice(servers)] if servers else []
        elif mode == utils.MODE_TYPES[1]:
            return servers
        raise ValueError(
            f"Invalid mode '{mode}' for node {node_id}. Expected 'replication' or 'partition'."
        )


def launch_server() -> Tuple[grpc.Server, SchedulerFront]:
    scheduler_server = SchedulerFront()
    server = start_server(scheduler_server)
    logging.info(f"[SCH] Scheduler server started on port {utils.SCHEDULER_PORT}")
    return server, scheduler_server


def start_server(scheduler_server):
    logging.info("[SCH] Starting gRPC server...")
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    scheduler_pb2_grpc.add_SchedulerServicer_to_server(scheduler_server, server)
    server.add_insecure_port(f"[::]:{utils.SCHEDULER_PORT}")
    logging.info("[SCH] Adding insecure port to server...")
    server.start()
    logging.info("[SCH] Server started successfully!")
    return server


if __name__ == "__main__":
    scheduler = Scheduler()
    scheduler.run()
