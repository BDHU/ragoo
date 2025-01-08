import grpc
from concurrent import futures
from typing import Tuple

from proto import scheduler_pb2
from proto import scheduler_pb2_grpc

def launch_server(scheduler_port: str, workload_gen_ip: str, workload_gen_port: str) -> Tuple[grpc.Server, scheduler_pb2_grpc.SchedulerServer]:
    scheduler_server = scheduler_pb2_grpc.SchedulerServer()
    server = start_server(scheduler_server, scheduler_port)
    return server, scheduler_server

def start_server(scheduler_server, receiver_port: str):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    scheduler_pb2_grpc.add_SchedulerServerServicer_to_server(scheduler_server, server)
    server.add_insecure_port(f"[::]:{receiver_port}")
    server.start()
    return server
