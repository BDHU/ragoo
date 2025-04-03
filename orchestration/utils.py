import dill
import socket
import logging

import os, sys

sys.path.append(os.environ['WORKSPACE_DIR'])

import ragoo

SCHEDULER_PORT = 50055
MODE_TYPES = ["replication", "partition"]


def load_node_config(file_path, logfile=None):
    try:
        with open(file_path, "rb") as file:
            return dill.load(file)
    except Exception as e:
        logging.basicConfig(
            filename=logfile,  # Log file name
            filemode='a',        # 'w' for overwrite, 'a' for append
            level=logging.ERROR   # Set log level
        )
        logging.error(f"Error loading node config with error: {e}")
        return -1


def get_ip_address():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()
