import json
import grpc
import sys
import time
import utils
import load_balancer
from typing import Tuple
from queue import Queue
from concurrent import futures
from protos import scheduler_pb2_grpc, node_pb2_grpc, node_pb2
from collections import defaultdict

import logging
import os

output_dir = os.environ["WORKSPACE_DIR"]
SCHEDULER_LOG_FILENAME = f"{output_dir}/log/scheduler.log"
os.makedirs(os.path.dirname(f"{output_dir}/log/"), exist_ok=True)
if os.path.exists(SCHEDULER_LOG_FILENAME):
    os.remove(SCHEDULER_LOG_FILENAME)
logging.basicConfig(
    filename=SCHEDULER_LOG_FILENAME,
    level=logging.INFO,
    filemode="w",
)


class SchedulerFront(scheduler_pb2_grpc.SchedulerServicer):
    def __init__(self):
        logging.info("[SCH]: Initializing SchedulerFront...")
        self.modes = json.loads(sys.argv[2].replace('\\"', '"'))
        logging.info(f"[SCH]: Modes {self.modes}")
        self.request_queue = Queue()
        logging.info("[SCH] Initializing request queue...")
        self.lb = load_balancer.LoadBalancer()
        self.id_to_servers = defaultdict(list)
        self.partitions = defaultdict(list)
        self.id_to_start_time = {}
        self.id_to_total_time = {}
        self.num_requests = 0

    def RegisterServer(self, request, context):
        node_info = json.loads(request.payload)
        node_id = node_info["node_id"]
        node_address = node_info["address"]
        self.id_to_servers[node_id].append(node_address)
        self.lb.add_address(node_id=node_id, address=node_address)
        logging.info(f"[SCH]: Registered server {node_id} at {node_address}")
        return node_pb2.Response(payload="")

    def RunRAG(self, request, context):
        self.num_requests += 1
        request_id = self.num_requests
        request_info = json.loads(request.payload)
        request_info["request_id"] = request_id
        self.request_queue.put(request_info)
        logging.info(f"[SCH]: Received RAG request {request_id}: {request_info}")
        self.id_to_start_time[request_id] = time.monotonic()
        return node_pb2.Response(payload="")
    
    def GetRequestMetrics(self, request, context):
        return node_pb2.Response(payload=json.dumps(self.id_to_total_time))

    def RecvResponse(self, request, context):
        response = json.loads(request.payload)
        node_id = response["node_id"]
        request_id = response["request_id"]
        self.lb.decrement_pending(response["address"])

        logging.info(
            f"[SCH]: Received response for request {request_id} from node {node_id}"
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
        self.server, self.scheduler_frontend = launch_server()
        logging.info(
            f"[SCH]: Initializing scheduler at address {utils.get_ip_address()}:{utils.SCHEDULER_PORT}"
        )
        self.computation_graph = utils.load_node_config(sys.argv[1])
        num_servers = int(sys.argv[3])

        logging.info("[SCH] Waiting for all node servers to register...")

        while (
            sum(len(v) for v in self.scheduler_frontend.id_to_servers.values())
            < num_servers
        ):
            time.sleep(1)

        logging.info("[SCH]: All node servers have registered...")

        self.id_to_stage = {}
        self.id_to_parameters = {}

    def run(self):
        while True:
            requests = self.scheduler_frontend.return_requests()
            for request in requests:
                logging.info(f"[SCH]: Running request {request}")
                request_id = request["request_id"]
                if request_id not in self.id_to_stage:
                    self.id_to_stage[request_id] = -1
                    self.id_to_parameters[request_id] = request["parameters"]

                self.id_to_stage[request_id] += 1
                pipeline_stage = self.id_to_stage[request_id]
                if pipeline_stage >= len(self.computation_graph):
                    end_time = time.monotonic()
                    total_time = end_time - self.scheduler_frontend.id_to_start_time[request_id] 
                    self.scheduler_frontend.id_to_total_time[request_id] = total_time
                    logging.info(
                        f"[SCH]: Finished request {request_id} in {total_time:.4f} seconds. Output: {request['output']}",
                    )
                    if len(self.scheduler_frontend.id_to_total_time) >= self.scheduler_frontend.num_requests:
                        logging.info("[SCH]: Total time for served requests", self.scheduler_frontend.id_to_total_time)
                else:
                    self.process(
                        request_id,
                        prev=(
                            request["query"]
                            if pipeline_stage == 0
                            else request["output"]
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
            f"[SCH]: Processing stage {self.id_to_stage[request_id]} for request {request_id} on addresses {addresses}",
        )
        for address in addresses:
            with grpc.insecure_channel(address) as channel:
                stub = node_pb2_grpc.NodeStub(channel)
                request_payload = self.format(request_id, prev, parameters, operation)
                stub.RecvRequest(node_pb2.Request(payload=request_payload))
                logging.info(
                    f"[SCH]: Sent request to {address} with payload: {request_payload}",
                )

    def get_addresses(self, node_id) -> list:
        servers = self.scheduler_frontend.id_to_servers.get(node_id, [])
        mode = self.scheduler_frontend.modes[node_id]
        if mode == utils.MODE_TYPES[0]:
            return [self.scheduler_frontend.lb.get_best_address(node_id)]
        elif mode == utils.MODE_TYPES[1]:
            return servers
        raise ValueError(
            f"Invalid mode '{mode}' for node {node_id}. Expected 'replication' or 'partition'."
        )


def launch_server() -> Tuple[grpc.Server, SchedulerFront]:
    scheduler_server = SchedulerFront()
    server = start_server(scheduler_server)
    return server, scheduler_server


def start_server(scheduler_server):
    logging.info("[SCH] Starting gRPC server...")
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    scheduler_pb2_grpc.add_SchedulerServicer_to_server(scheduler_server, server)
    server.add_insecure_port(f"[::]:{utils.SCHEDULER_PORT}")
    logging.info("[SCH] Adding insecure port to server...")
    server.start()
    return server


if __name__ == "__main__":
    scheduler = Scheduler()
    scheduler.run()
