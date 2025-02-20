import dill
import socket

SCHEDULER_PORT = 50051
MODE_TYPES = ["replication", "partition"]


def load_node_config(file_path):
    try:
        with open(file_path, "rb") as file:
            return dill.load(file)
    except Exception as e:
        print(f"Error loading node config: {e}")


def get_client_ip(context):
    peer_info = context.peer()
    if peer_info.startswith("ipv4:") or peer_info.startswith("ipv6:"):
        return peer_info.split(":")[1]
    return None


def get_ip_address():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()
