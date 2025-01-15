import json
from server_utils import launch_server


class Augmenter:
    def __init__(self, server_port: str, workload_gen_ip: str, workload_gen_port: str):
        self.server, self.augmenter_frontend = launch_server(
            server_port, workload_gen_ip, workload_gen_port
        )

    def run_augmenter(self):
        while True:
            requests = self.augmenter_frontend.return_request()
            for request in requests:
                parsed_data = json.loads(request)
                print("Processing request:", parsed_data)
