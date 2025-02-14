import sys
import os
import dill
from pssh.clients import ParallelSSHClient
from tempfile import NamedTemporaryFile
from collections import defaultdict


def read_config(config_file_path, class_instance_counts):
    if not os.path.exists(config_file_path):
        print(f"Error: Config file {config_file_path} not found.")
        sys.exit(1)

    node_instance_counts = {}
    with open(config_file_path, "r") as file:
        lines = file.readlines()
        node_instance_counts = {
            key.strip(): int(value.strip()) * class_instance_counts.get(key.strip(), 0)
            for key, value in [line.strip().split("=") for line in lines[:-1]]
        }

    mode_type = lines[-1].strip().lower()
    if mode_type not in ["replication", "partition"]:
        print("Error: Mode must be 'replication' or 'partition'.")
        sys.exit(1)

    return node_instance_counts, mode_type


def create_dill_file(data):
    with NamedTemporaryFile(delete=False) as temp_file:
        dill.dump(data, temp_file)
        return temp_file.name


def start_process(client, host, script, data, *args):
    temp_file_path = create_dill_file(data)
    client.copy_file(temp_file_path, f"/tmp/config.dill", host)
    client.run_command(
        f"python3 {script} /tmp/config.dill {' '.join(map(str, args))}", hosts=[host]
    )


def start_servers(computation_graph, node_counts, mode, hosts):
    client, scheduler_host = ParallelSSHClient(hosts), hosts[0]
    start_process(
        client,
        scheduler_host,
        "orchestration/scheduler.py",
        computation_graph,
        mode,
        len(hosts) - 1,
    )

    node_hosts, node_index = hosts[1:], 0
    instantiated_ids = set()
    for node in computation_graph:
        node_type = node["calling_class"]
        obj_id = node["calling_obj_id"]

        if obj_id not in instantiated_ids and node_type in node_counts:
            instantiated_ids.add(obj_id)
            count = node_counts[node_type]
            for _ in range(count):
                start_process(
                    client,
                    node_hosts[node_index],
                    "orchestration/node.py",
                    node,
                    scheduler_host,
                )
                node_index += 1


def compute_calling_class_counts(computation_graph):
    calling_class_counts = defaultdict(int)
    instance_tracker = set()

    for node in computation_graph:
        obj_id = node["calling_obj_id"]
        class_type = node["calling_class"]

        if obj_id not in instance_tracker:
            instance_tracker.add(obj_id)
            calling_class_counts[class_type] += 1

    return calling_class_counts


def run(computation_graph, hosts=None, config_file="config.txt"):
    config_file = os.path.join(os.path.dirname(__file__), config_file)
    calling_class_counts = compute_calling_class_counts(computation_graph)
    node_counts, mode = read_config(config_file, calling_class_counts)
    if not hosts:
        hosts = ["localhost"] * (sum(node_counts.values()) + 1)
    start_servers(computation_graph, node_counts, mode, hosts)
