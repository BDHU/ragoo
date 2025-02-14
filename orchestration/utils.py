import dill
import socket
import subprocess
import os
import xml.etree.ElementTree as ET

SCHEDULER_PORT = 50051


def get_ip_address():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()


def load_node_config(file_path):
    try:
        with open(file_path, "rb") as file:
            return dill.load(file)
    except Exception as e:
        print(f"Error loading node config: {e}")


def get_manifest():
    return subprocess.check_output(["geni-get", "manifest"], universal_newlines=True)
