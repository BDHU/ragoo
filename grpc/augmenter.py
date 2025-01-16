import json
import grpc
from server_utils import launch_server
from proto import workload_gen_pb2_grpc, workload_gen_pb2


class Augmenter:
    def __init__(self, server_port: str, workload_gen_ip: str, workload_gen_port: str):
        self.server, self.augmenter_frontend = launch_server(
            server_port, workload_gen_ip, workload_gen_port
        )
        self.address = f"localhost:{server_port}"
        self.workload_gen_address = f"{workload_gen_ip}:{workload_gen_port}"

    def run_augmenter(self):
        while True:
            requests = self.augmenter_frontend.return_request()
            for request in requests:
                parsed_data = json.loads(request)
                print("Processing request:", parsed_data)
                with grpc.insecure_channel(self.workload_gen_address) as channel:
                    stub = workload_gen_pb2_grpc.WorkloadGenStub(channel)
                    stub.RecvResponse(
                        workload_gen_pb2.Response(payload="Sample response")
                    )
