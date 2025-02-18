import dill

SCHEDULER_PORT = 50051
MODE_TYPES = ["replication", "partitioning"]


def load_node_config(file_path):
    try:
        with open(file_path, "rb") as file:
            return dill.load(file)
    except Exception as e:
        print(f"Error loading node config: {e}")
