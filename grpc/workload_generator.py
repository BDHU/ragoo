import threading
import grpc
from augmenter import Augmenter
from proto import augmenter_pb2_grpc, augmenter_pb2
from proto import workload_gen_pb2_grpc
from google.protobuf.empty_pb2 import Empty
from concurrent import futures


class WorkloadGenServicer(workload_gen_pb2_grpc.WorkloadGenServicer):
    def RecvResponse(self, response, context):
        print("Received response:", response.payload)
        return Empty()


class WorkloadGenerator:
    def __init__(self, workload_gen_ip: str, workload_gen_port: str):
        self.workload_gen_ip = workload_gen_ip
        self.workload_gen_port = workload_gen_port
        self.augmenters = []

    def serve(self):
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
        workload_gen_pb2_grpc.add_WorkloadGenServicer_to_server(
            WorkloadGenServicer(), server
        )
        server.add_insecure_port(f"[::]:{self.workload_gen_port}")
        server.start()
        print(f"Server started on port {self.workload_gen_port}")
        server.wait_for_termination()

    def execute(self, tasks: list, num_augmenters: int, base_server_port: int = 50051):
        server_thread = threading.Thread(target=self.serve)
        server_thread.start()

        self.instantiate(num_augmenters, base_server_port)

        self.assign_tasks(tasks)

    def instantiate(self, num_augmenters: int, base_server_port: int):
        self.augmenters = [
            Augmenter(
                str(base_server_port + i), self.workload_gen_ip, self.workload_gen_port
            )
            for i in range(num_augmenters)
        ]

        for augmenter in self.augmenters:
            thread = threading.Thread(target=augmenter.run_augmenter)
            thread.start()

    def assign_tasks(self, tasks: list):
        for i, task in enumerate(tasks):
            augmenter = self.augmenters[i % len(self.augmenters)]
            with grpc.insecure_channel(augmenter.address) as channel:
                stub = augmenter_pb2_grpc.AugmenterStub(channel)
                stub.RecvRequest(augmenter_pb2.Request(payload=task))


if __name__ == "__main__":
    workload_gen = WorkloadGenerator("localhost", "6001")
    try:
        workload_gen.execute(
            [
                '{"request_id": 1, "data": "data"}',
                '{"request_id": 2, "data": "more_data"}',
                '{"request_id": 3, "data": "even_more_data"}',
            ],
            2,
        )
    except KeyboardInterrupt:
        print("Exiting...")
