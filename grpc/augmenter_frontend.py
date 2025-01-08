import grpc
from queue import Queue

class AugmenterFront:
    def __init__(self):
        self.request_queue = Queue()

    def RecvRequest(self, request):
        self.request_queue.put(request)
        return f"Received {request}"

    def return_request(self):
        requests = []
        while not self.request_queue.empty():
            requests.append(self.request_queue.get())
        return requests
    