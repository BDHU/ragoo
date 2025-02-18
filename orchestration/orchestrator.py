import json
import os
import dill
from pssh.clients import SSHClient
from tempfile import NamedTemporaryFile
import utils

file_num = 0
script_dir = os.path.abspath(os.path.dirname(__file__)) + "/"
output_dir = "/tmp/pssh_logs"
os.makedirs(output_dir, exist_ok=True)
GLOBAL_LOG_FILE = f"{output_dir}/orchestrator.log"


def read_config(config_file_path, class_instance_counts):
    modes = {}
    node_counts = {}
    total_count = 0

    with open(config_file_path, "r") as file:
        lines = file.readlines()

    for i in range(0, len(lines), 2):
        if i + 1 >= len(lines):
            raise ValueError("Incomplete configuration file.")

        component, count = map(str.strip, lines[i].split("=", 1))

        if component not in node_counts:
            raise ValueError(f"Invalid node type: {component}")

        node_counts[component] = int(count)
        total_count += class_instance_counts[component] * node_counts[component]

        mode = lines[i + 1].strip().lower()
        if mode not in utils.MODE_TYPES:
            raise ValueError(f"Invalid mode type: {mode}")

        modes[component] = mode

    return node_counts, modes, total_count


def create_dill_file(data):
    with NamedTemporaryFile(delete=False) as temp_file:
        dill.dump(data, temp_file)
        return temp_file.name


def start_process(host, script, data, *args):
    global file_num
    client = SSHClient(host)
    file_path = f"/tmp/config{file_num}.dill"
    file_num += 1
    client.copy_file(create_dill_file(data), file_path)

    command = (
        f"nohup bash -c 'export WORKSPACE_DIR=\"{os.environ['WORKSPACE_DIR']}\" && "
        f"export GOOGLE_KEY=\"{os.environ['GOOGLE_KEY']}\" && "
        f"PYTHONUNBUFFERED=1 python3 {script} {file_path} {' '.join(map(str, args))} "
        f">> {GLOBAL_LOG_FILE} 2>&1' &"
    )

    client.run_command(command)


def start_servers(computation_graph, node_counts, modes, hosts):
    start_process(
        hosts[0],
        f"{script_dir}scheduler.py",
        computation_graph,
        modes,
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


def get_obj_id_modes(computation_graph, modes):
    mode_dict = {}
    for node in computation_graph:
        class_type = node["calling_class"]
        if class_type in modes:
            mode_dict[node["calling_obj_id"]] = modes[class_type]
    return json.dumps(mode_dict)


def run(computation_graph, hosts=None, config_file="config.txt"):
    config_path = os.path.join(os.path.dirname(__file__), config_file)
    node_counts, modes, count = read_config(
        config_path,
        compute_calling_class_counts(computation_graph),
    )

    if not hosts:
        hosts = ["localhost"] * (count + 1)  # +1 for scheduler

    start_servers(
        computation_graph,
        node_counts,
        get_obj_id_modes(computation_graph, modes),
        hosts,
    )

    print(f"=== Logs are being written to {GLOBAL_LOG_FILE} ===")
