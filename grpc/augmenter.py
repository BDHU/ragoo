from augmenter_frontend import AugmenterFront
from server_utils import launch_server

class Augmenter:
    def __init__(self, scheduler_port, workload_gen_ip, workload_gen_port):
        self.augmenter_frontend = AugmenterFront()
        self.server, self.scheduler_server = launch_server(scheduler_port, workload_gen_ip, workload_gen_port)

    def run_augmenter(self):
        while True:
            requests = self.augmenter_frontend.return_request()
            for request in requests:
                self.process_request(request)

    def process_request(self, request):
        pass
    