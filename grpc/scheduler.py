import json
import grpc
from typing import Tuple
from queue import Queue
from concurrent import futures
from proto import scheduler_pb2_grpc, augmenter_pb2_grpc, augmenter_pb2
import sys


class SchedulerFront(scheduler_pb2_grpc.SchedulerServicer):
    def __init__(self):
        super().__init__()
        self.response_queue = Queue()
        self.retrievers = []
        self.augmenters = []
        self.generators = []

    def RegisterServer(self, request, context):
        server_address, metadata = request.address, request.metadata
        self.augmenters.append(server_address)
        return augmenter_pb2.StatusResponse(success=True)

    def RecvResponse(self, response, context):
        try:
            payload = json.loads(response.payload)
            if "id" in payload and payload["id"]:
                self.response_queue.put(payload)
                return augmenter_pb2.StatusResponse(success=True)
        except Exception as e:
            print("Error processing request", e)
        return augmenter_pb2.StatusResponse(success=False)

    def return_responses(self):
        responses = []
        while not self.response_queue.empty():
            responses.append(self.response_queue.get())
        return responses


# Data, Id, Config, Source
class Scheduler:
    def __init__(self, server_port: str):
        self.server, self.scheduler_frontend = launch_server(server_port)

    def run_scheduler(self):
        while True:
            responses = self.scheduler_frontend.return_responses()
            for response in responses:
                # TO-DO: Process each response, take next step, send
                pass

    def send_request(self, request: str, address: str):
        with grpc.insecure_channel(address) as channel:
            stub = augmenter_pb2_grpc.AugmenterStub(channel)
            stub.RecvRequest(augmenter_pb2.Request(payload=request))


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
