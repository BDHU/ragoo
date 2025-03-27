import json
import time
import grpc
import sys
import os
import importlib
import inspect
import utils
from typing import Tuple
from concurrent import futures
from queue import Queue
from protos import node_pb2, node_pb2_grpc, scheduler_pb2_grpc, scheduler_pb2
from vllm import RequestOutput

project_root = os.environ["WORKSPACE_DIR"]
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import logging

output_dir = os.environ["WORKSPACE_DIR"]
NODE_LOG_FILENAME = f"{output_dir}/log/node.log"
os.makedirs(os.path.dirname(f"{output_dir}/log/"), exist_ok=True)
# if os.path.exists(NODE_LOG_FILENAME):
#     os.remove(NODE_LOG_FILENAME)
logging.basicConfig(
    filename=NODE_LOG_FILENAME,
    level=logging.INFO,
    filemode="a",
)

from ragoo.rag.retrieve import ChromaRetriever
from ragoo.core.graph import CallNode


class NodeFront(node_pb2_grpc.NodeServicer):
    def __init__(self):
        self.request_queue = Queue()

    def RecvRequest(self, request, context):
        self.request_queue.put(request.payload)
        return node_pb2.Response(payload="")

    def return_requests(self):
        requests = []
        while not self.request_queue.empty():
            requests.append(self.request_queue.get())
        return requests


class Node:
    def __init__(self):
        logging.info(f"[NODE]: Initializing node...")
        self.scheduler_address = f"{sys.argv[2]}:{utils.SCHEDULER_PORT}"
        self.server, self.node_frontend, self.server_address = launch_server()
        self.initialize_component()
        self.register_server()

    def initialize_component(self):
        parameters = utils.load_node_config(sys.argv[1])
        module = importlib.import_module(parameters["calling_class_import_module"])
        RAGComponent = getattr(module, parameters["calling_class"])
        logging.info(
            f"[NODE {self.server_address}]: Initializing component {RAGComponent}"
        )
        try:
            self.rag_component = RAGComponent(
                *parameters["calling_class_init_params"].pop("args", ()),
                **parameters["calling_class_init_params"].pop("kwargs", {}),
                **parameters["calling_class_init_params"],
            )
        except:
            logging.exception(
                f"[NODE {self.server_address}]: Failed to initialize component {RAGComponent}"
            )
        logging.info(
            f"[NODE {self.server_address}]: Initialized component {self.rag_component}"
        )
        self.node_id = str(parameters["calling_obj_id"])

    def register_server(self):
        with grpc.insecure_channel(self.scheduler_address) as channel:
            stub = scheduler_pb2_grpc.SchedulerStub(channel)
            stub.RegisterServer(
                scheduler_pb2.Request(
                    payload=json.dumps(
                        {"node_id": self.node_id, "address": self.server_address}
                    )
                )
            )
            logging.info(
                f"[NODE {self.server_address}] ({self.rag_component}): Registered with scheduler"
            )

    def run(self):
        try:
            while True:
                requests = self.node_frontend.return_requests()
                for request in requests:
                    self.process(json.loads(request))
        except Exception as e:
            logging.exception(e)

    def process(self, request):
        start = time.monotonic()
        module = importlib.import_module(request["func_module"])
        func_name = request["func_name"]
        func = getattr(module, func_name, None) or getattr(
            self.rag_component, func_name, None
        )
        args = request.get("args", ())
        kwargs = request.get("kwargs", {})

        if (
            isinstance(self.rag_component, ChromaRetriever)
            and func_name == "query"
            and "query_texts" not in kwargs
            and (
                (
                    isinstance(args[0], str)
                    or (
                        isinstance(args[0], list)
                        and all(isinstance(x, str) for x in args[0])
                    )
                )
            )
        ):
            kwargs["query_texts"] = args.pop(0)

        if inspect.ismethod(func):
            response = func(*args, **kwargs)
        else:
            response = func(self.rag_component, *args, **kwargs)

        if isinstance(response, CallNode):
            response = response.get()

        if isinstance(response, list) and isinstance(
            response[0], RequestOutput
        ):  # Does not work for batched requests
            response = response[0].outputs[0].text

        response_payload = json.dumps(
            {
                "request_id": request["request_id"],
                "node_id": self.node_id,
                "output": response,
                "address": self.server_address,
            }
        )

        with grpc.insecure_channel(self.scheduler_address) as channel:
            stub = scheduler_pb2_grpc.SchedulerStub(channel)
            stub.RecvResponse(scheduler_pb2.Request(payload=response_payload))

        end = time.monotonic()
        logging.info(
            f"[NODE {self.server_address} ({self.rag_component})]: Responded with {response_payload} in {(end - start):.4f} seconds."
        )


def launch_server() -> Tuple[grpc.Server, NodeFront, str]:
    node_server = NodeFront()
    server, server_port = start_server(node_server)
    server_address = f"{utils.get_ip_address()}:{server_port}"
    logging.info(f"[NODE {server_address}]: Server started.")
    return server, node_server, server_address


def start_server(node_server):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    node_pb2_grpc.add_NodeServicer_to_server(node_server, server)
    port = server.add_insecure_port("[::]:0")
    server.start()
    return server, port


if __name__ == "__main__":
    node = Node()
    node.run()
