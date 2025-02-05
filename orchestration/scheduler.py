import json
import grpc
from typing import Tuple
from queue import Queue
from concurrent import futures
from protos import scheduler_pb2_grpc, node_pb2_grpc, node_pb2
import sys
import dill


class SchedulerFront(scheduler_pb2_grpc.SchedulerServicer):
    def __init__(self):
        super().__init__()
        self.response_queue = Queue()
        self.id_to_server = {}

    def RegisterServer(self, request, context):
        server_address, metadata = request.address, int(request.metadata)
        self.id_to_server[metadata] = server_address
        print("Registered server", metadata, "at", server_address)
        return node_pb2.StatusResponse(success=True)

    def RecvResponse(self, response, context):
        try:
            payload = json.loads(response.payload)
            print("Received response", payload)
            return node_pb2.StatusResponse(success=True)

            if "id" in payload and payload["id"]:
                # self.response_queue.put(payload)
                return node_pb2.StatusResponse(success=True)
        except Exception as e:
            print("Error processing request", e)
        return node_pb2.StatusResponse(success=False)

    def return_responses(self):
        responses = []
        while not self.response_queue.empty():
            responses.append(self.response_queue.get())
        return responses


class Scheduler:
    def __init__(self, server_port: str):
        self.server, self.scheduler_frontend = launch_server(server_port)
        self.computation_graph = dill.loads(sys.stdin.buffer.read())

        import time

        id_set = {node.get("calling_obj_id") for node in self.computation_graph}
        while len(id_set) != len(self.scheduler_frontend.id_to_server):
            time.sleep(1)

        print("All servers registered. Starting computation...")
        self.send_request()

    def run_scheduler(self):
        while True:
            responses = self.scheduler_frontend.return_responses()
            for response in responses:
                self.send_request(response)

    def send_request(self, *args, **kwargs):
        if not self.computation_graph:
            return

        request = self.computation_graph.pop(0)
        if address := self.scheduler_frontend.id_to_server.get(
            request.pop("calling_obj_id", None)
        ):
            with grpc.insecure_channel(address) as channel:
                for key in (
                    "calling_obj",
                    "calling_obj_module",
                    "calling_class_init_params",
                ):
                    request.pop(key, None)

                request.update({"args": args, "kwargs": kwargs})
                node_pb2_grpc.NodeStub(channel).RecvRequest(
                    node_pb2.Request(payload=json.dumps(request))
                )
                print("Sent request to", address)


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
    scheduler = Scheduler(server_port)
    scheduler.run_scheduler()
