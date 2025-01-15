from queue import Queue
from google.protobuf.empty_pb2 import Empty

from proto import augmenter_pb2_grpc


class AugmenterFront(augmenter_pb2_grpc.AugmenterServicer):
    def __init__(self, workload_gen_ip, workload_gen_port):
        super().__init__()
        self.workload_gen_ip = workload_gen_ip
        self.workload_gen_port = workload_gen_port
        self.request_queue = Queue()

    def RecvRequest(self, request: str, context):
        print("Received request with payload:", request.request_payload)
        self.request_queue.put(request.request_payload)
        return Empty()

    def return_request(self):
        requests = []
        while not self.request_queue.empty():
            requests.append(self.request_queue.get())
        return requests
