import json
import grpc
import sys
from typing import Tuple
from queue import Queue
from concurrent import futures
from google.protobuf.empty_pb2 import Empty
from proto import augmenter_pb2_grpc, scheduler_pb2_grpc, scheduler_pb2


class AugmenterFront(augmenter_pb2_grpc.AugmenterServicer):
    def __init__(self):
        super().__init__()
        self.request_queue = Queue()

    def RecvRequest(self, request, context):
        try:
            payload = json.loads(request.payload)
            if "id" in payload and payload["id"]:
                self.request_queue.put(payload)
        except Exception as e:
            print("Error processing request:", e)
        return Empty()

    def return_requests(self):
        requests = []
        while not self.request_queue.empty():
            requests.append(self.request_queue.get())
        return requests


class Augmenter:
    def __init__(self, scheduler_address: str):
        self.server, self.augmenter_frontend, self.server_address = launch_server()
        self.scheduler_address = scheduler_address

    def register_server(self):
        with grpc.insecure_channel(self.scheduler_address) as channel:
            stub = scheduler_pb2_grpc.SchedulerStub(channel)
            stub.RegisterServer(
                scheduler_pb2.ServerAddress(address=self.server_address)
            )

    def run_augmenter(self):
        while True:
            requests = self.augmenter_frontend.return_requests()
            for request in requests:
                # TO-DO: Process request and send it back with ID
                self.send_response(request)

    def send_response(self, response):
        with grpc.insecure_channel(self.scheduler_address) as channel:
            stub = scheduler_pb2_grpc.SchedulerStub(channel)
            stub.RecvResponse(
                scheduler_pb2.RequestResponse(payload=json.dumps(response))
            )


def launch_server() -> Tuple[grpc.Server, AugmenterFront]:
    augmenter_server = AugmenterFront()
    server, server_port = start_server(augmenter_server)
    server_address = f"localhost:{server_port}"
    print("Augmenter server started at", server_address)
    return server, augmenter_server, server_address


def start_server(augmenter_server):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    augmenter_pb2_grpc.add_AugmenterServicer_to_server(augmenter_server, server)
    port = server.add_insecure_port("[::]:0")
    server.start()
    return server, port


if __name__ == "__main__":
    scheduler_address = sys.argv[1]
    augmenter = Augmenter(scheduler_address)
    augmenter.register_server()
    augmenter.run_augmenter()
