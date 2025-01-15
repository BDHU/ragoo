import threading
from augmenter import Augmenter
from proto.augmenter_pb2 import Request
from google.protobuf.empty_pb2 import Empty


class WorkloadGenerator:
    def __init__(self, workload_gen_ip: str, workload_gen_port: str):
        self.workload_gen_ip = workload_gen_ip
        self.workload_gen_port = workload_gen_port
        self.augmenters = []

    def execute(self, tasks: list, num_augmenters: int, base_server_port: int = 50051):
        self.instantiate(num_augmenters, base_server_port)
        self.assign_tasks(tasks)

    def instantiate(self, num_augmenters: int, base_server_port: int = 50051):
        self.augmenters = [
            Augmenter(
                str(base_server_port + i), self.workload_gen_ip, self.workload_gen_port
            )
            for i in range(num_augmenters)
        ]

        threads = []
        for augmenter in self.augmenters:
            thread = threading.Thread(target=augmenter.run_augmenter)
            thread.start()
            threads.append(thread)

        print(f"{num_augmenters} augmenters instantiated and running.")

    def assign_tasks(self, tasks: list):
        if not self.augmenters:
            print("No augmenters available. Instantiate augmenters first.")
            return

        for i, task in enumerate(tasks):
            augmenter = self.augmenters[i % len(self.augmenters)]
            try:
                request = Request(request_payload=task)
                augmenter.stub.RecvRequest(request)
                print(
                    f"Task '{task}' assigned to augmenter on port {augmenter.server_port}"
                )
            except Exception as e:
                print(
                    f"Failed to assign task '{task}' to augmenter on port {augmenter.server_port}: {e}"
                )

    def RecvResponse(self, response):
        print("Received response:", response.response_payload)
        return Empty()
