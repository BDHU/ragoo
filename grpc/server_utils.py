import grpc
from concurrent import futures
from typing import Tuple

import augmenter_frontend
from proto import augmenter_pb2_grpc


def launch_server(
    server_port: str, workload_gen_ip: str, workload_gen_port: str
) -> Tuple[grpc.Server, augmenter_frontend.AugmenterFront]:
    augmenter_server = augmenter_frontend.AugmenterFront(
        workload_gen_ip, workload_gen_port
    )
    server = start_server(augmenter_server, server_port)
    print("Server started on port", server_port)
    return server, augmenter_server


def start_server(augmenter_server, receiver_port: str):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    augmenter_pb2_grpc.add_AugmenterServicer_to_server(augmenter_server, server)
    server.add_insecure_port(f"[::]:{receiver_port}")
    server.start()
    return server
