import dill
import socket
import urllib.parse

SCHEDULER_PORT = 50055
MODE_TYPES = ["replication", "partition"]


def load_node_config(file_path):
    try:
        with open(file_path, "rb") as file:
            return dill.load(file)
    except Exception as e:
        print(f"Error loading node config: {e}")


def get_ip_address():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()
