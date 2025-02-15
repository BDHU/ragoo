import sys
import os
import dill
from pssh.clients import SSHClient
from tempfile import NamedTemporaryFile
from collections import defaultdict
from pssh.clients import SSHClient

file_num = 0
script_dir = os.path.abspath(os.path.dirname(__file__)) + "/"
output_dir = "/tmp/pssh_logs"
os.makedirs(output_dir, exist_ok=True)
GLOBAL_LOG_FILE = f"{output_dir}/orchestrator.log"


def read_config(config_file_path, class_instance_counts):
    node_instance_counts = {}
    with open(config_file_path, "r") as file:
        lines = file.readlines()

    mode_type = lines[-1].strip().lower()
    config_lines = lines[:-1]
    count = 0
    for line in config_lines:
        line = line.strip()
        key, value = map(str.strip, line.split("=", 1))
        node_instance_counts[key] = int(value)
        count += class_instance_counts[key] * node_instance_counts[key]
    return node_instance_counts, mode_type, count


def create_dill_file(data):
    with NamedTemporaryFile(delete=False) as temp_file:
        dill.dump(data, temp_file)
        return temp_file.name


def start_process(host, script, data, *args):
    global file_num
    temp_file_path = create_dill_file(data)
    file_path = f"/tmp/config{file_num}.dill"
    file_num += 1

    client = SSHClient(host)
    client.copy_file(temp_file_path, file_path)

    command = (
        f"nohup bash -c 'export WORKSPACE_DIR=\"{os.environ['WORKSPACE_DIR']}\" && "
        f"export GOOGLE_KEY=\"{os.environ['GOOGLE_KEY']}\" && "
        f"PYTHONUNBUFFERED=1 python3 {script} {file_path} {' '.join(map(str, args))} "
        f">> {GLOBAL_LOG_FILE} 2>&1' &"
    )

    client.run_command(command)


def start_servers(computation_graph, node_counts, mode, hosts):
    start_process(
        hosts[0],
        f"{script_dir}scheduler.py",
        computation_graph,
        mode,
        len(hosts) - 1,
    )
    node_index = 1
    instantiated_ids = set()
    for node in computation_graph:
        node_type = node["calling_class"]
        obj_id = node["calling_obj_id"]
        if obj_id not in instantiated_ids and node_type in node_counts:
            instantiated_ids.add(obj_id)
            count = node_counts[node_type]
            for _ in range(count):
                start_process(
                    hosts[node_index],
                    f"{script_dir}node.py",
                    node,
                    hosts[0],
                )
                node_index += 1


def compute_calling_class_counts(computation_graph):
    from collections import defaultdict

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
    config_path = os.path.join(os.path.dirname(__file__), config_file)
    node_counts, mode, count = read_config(
        config_path,
        compute_calling_class_counts(computation_graph),
    )

    if not hosts:
        hosts = ["localhost"] * (count + 1)  # +1 for scheduler
    start_servers(computation_graph, node_counts, mode, hosts)

    print(f"=== All logs are being written to {GLOBAL_LOG_FILE} ===")
