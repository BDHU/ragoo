import dill
import json
import grpc
import sys
import os
from typing import Tuple
from queue import Queue
from concurrent import futures
from protos import node_pb2, node_pb2_grpc, scheduler_pb2_grpc, scheduler_pb2
import importlib
import inspect

project_root = os.environ["WORKSPACE_DIR"]
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ragoo.core.graph import CallNode


class NodeFront(node_pb2_grpc.NodeServicer):
    def __init__(self):
        super().__init__()
        self.request_queue = Queue()

    def RecvRequest(self, request, context):
        try:
            self.request_queue.put(request.payload)
            return node_pb2.StatusResponse(success=True)
        except Exception as e:
            print("Error processing request:", e)
            return node_pb2.StatusResponse(success=False)

    def return_requests(self):
        requests = []
        while not self.request_queue.empty():
            requests.append(self.request_queue.get())
        return requests


class Node:
    def __init__(self, scheduler_address: str):
        self.server, self.node_frontend, self.server_address = launch_server()
        self.scheduler_address = scheduler_address

        parameters = dill.loads(sys.stdin.buffer.read())
        module = importlib.import_module(parameters["calling_class_import_module"])
        RAGComponent = getattr(module, parameters["calling_class"])
        self.rag_component = RAGComponent(
            *parameters["calling_class_init_params"].pop("args", ()),
            **parameters["calling_class_init_params"].pop("kwargs", {}),
            **parameters["calling_class_init_params"],
        )
        self.node_id = parameters["calling_obj_id"]
        self.register_server()

    def register_server(self):
        with grpc.insecure_channel(self.scheduler_address) as channel:
            stub = scheduler_pb2_grpc.SchedulerStub(channel)
            stub.RegisterServer(
                scheduler_pb2.ServerAddress(
                    address=self.server_address, metadata=str(self.node_id)
                )
            )

    def run_node(self):
        while True:
            requests = self.node_frontend.return_requests()
            for raw_request in requests:
                # TO-DO: Process request and send it back with ID
                request = json.loads(raw_request)
                print("Received request", request)
                module = importlib.import_module(request["func_module"])
                func = getattr(module, request["func_name"], None) or getattr(
                    self.rag_component, request["func_name"], None
                )

                args = request.get("args", ())
                kwargs = request.get("kwargs", {})

                if inspect.ismethod(func):
                    response = func(*args, **kwargs)
                else:
                    response = func(self.rag_component, *args, **kwargs)

                if isinstance(response, CallNode):
                    response = response.get()
                self.send_response(response)

    def send_response(self, response):
        with grpc.insecure_channel(self.scheduler_address) as channel:
            stub = scheduler_pb2_grpc.SchedulerStub(channel)
            stub.RecvResponse(
                scheduler_pb2.RequestResponse(payload=json.dumps(response))
            )


def launch_server() -> Tuple[grpc.Server, NodeFront]:
    node_server = NodeFront()
    server, server_port = start_server(node_server)
    server_address = f"localhost:{server_port}"
    print("Node server started at", server_address)
    return server, node_server, server_address


def start_server(node_server):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    node_pb2_grpc.add_NodeServicer_to_server(node_server, server)
    port = server.add_insecure_port("[::]:0")
    server.start()
    return server, port


if __name__ == "__main__":
    scheduler_address = sys.argv[1]
    node = Node(scheduler_address)
    node.run_node()
