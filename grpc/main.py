from augmenter import Augmenter
from proto import augmenter_pb2_grpc, augmenter_pb2
import grpc
import threading

def send_requests_to_augmenter(server_address, payloads):
    with grpc.insecure_channel(server_address) as channel:
        stub = augmenter_pb2_grpc.AugmenterStub(channel)
        for payload in payloads:
            request = augmenter_pb2.Request(request_payload=payload)
            stub.RecvRequest(request)
            print(f"Sent request to {server_address}: {payload}")

if __name__ == "__main__":
    augmenter1 = Augmenter("50051", "localhost", "50052")
    augmenter2 = Augmenter("50053", "localhost", "50052")

    augmenter_threads = []
    for augmenter in [augmenter1, augmenter2]:
        thread = threading.Thread(target=augmenter.run_augmenter)
        thread.start()
        augmenter_threads.append(thread)

    sample_request_payloads = [
        '{"request_id": 1, "data": "data"}',
        '{"request_id": 2, "data": "more_data"}',
        '{"request_id": 3, "data": "even_more_data"}',
    ]

    augmenter1_payloads = sample_request_payloads[:2]
    augmenter2_payloads = sample_request_payloads[2:]

    send_requests_to_augmenter("localhost:50051", augmenter1_payloads)
    send_requests_to_augmenter("localhost:50053", augmenter2_payloads)

    for thread in augmenter_threads:
        thread.join()
