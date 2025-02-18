import json
import os
import dill
from pssh.clients import SSHClient
from tempfile import NamedTemporaryFile
from .utils import MODE_TYPES
import shlex

file_num = 0
script_dir = os.path.abspath(os.path.dirname(__file__)) + "/"
output_dir = "/tmp/pssh_logs"
os.makedirs(output_dir, exist_ok=True)
GLOBAL_LOG_FILE = f"{output_dir}/orchestrator.log"

def read_config(config_file_path, instance_counts):
    modes = {}
    node_counts = {}
    total_count = 0

    with open(config_file_path, "r") as file:
        # lines = file.readlines()
        data = json.load(file)
        
    ssh_config = data["ssh_config"]
    rag_info = data["RAG"]
    for r in rag_info:
        component = r["name"].strip()
        count = r["num_instances"]
        mode = r["mode"].strip()
        if mode not in MODE_TYPES:
            raise ValueError(f"Invalid mode type: {mode}")
        node_counts[component] = count
        total_count += instance_counts[component] * node_counts[component]
        modes[component] = mode

    return node_counts, modes, total_count, ssh_config


def create_dill_file(data):
    with NamedTemporaryFile(delete=False) as temp_file:
        dill.dump(data, temp_file)
        return temp_file.name


def start_process(host, script, data, *args, **kwargs):
    global file_num
    if "ssh_config" in kwargs:
        ssh_config = kwargs["ssh_config"]
        client = SSHClient(host, user=ssh_config["user"], password=ssh_config["password"])
    else:
        client = SSHClient(host)
    file_path = f"/tmp/config{file_num}.dill"
    file_num += 1
    client.copy_file(create_dill_file(data), file_path)

    command = (
        f"nohup bash -c `export WORKSPACE_DIR=\"{os.environ['WORKSPACE_DIR']}\" && "
        f"export GOOGLE_KEY=\"{os.environ['GOOGLE_KEY']}\" && "
        f"PYTHONUNBUFFERED=1 python3 {script} {file_path} {' '.join(arg for arg in args)} "
        f">> {GLOBAL_LOG_FILE} 2>&1` &"
    )

    client.run_command(command)


def start_servers(computation_graph, node_counts, modes, hosts, ssh_config):
    print(f"=== Logs are being written to {GLOBAL_LOG_FILE} ===")
    start_process(
        hosts[0],
        f"{script_dir}scheduler.py",
        computation_graph,
        modes,
        str(len(hosts) - 1),
        ssh_config=ssh_config,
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
                    ssh_config=ssh_config,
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
    mode_dict = {
        node["calling_obj_id"]: modes[node["calling_class"]]
        for node in computation_graph
    }
    return shlex.quote(json.dumps(mode_dict).replace('"', '\\"'))


def run(computation_graph, hosts=None, config_file="config.txt"):
    config_path = os.path.join(os.path.dirname(__file__), config_file)
    node_counts, modes, count, ssh_config = read_config(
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
        ssh_config,
    )
