import json
import os
import dill
from pssh.clients import SSHClient
from tempfile import NamedTemporaryFile
from .utils import MODE_TYPES
from collections import defaultdict
import shlex

file_num = 0
script_dir = os.path.abspath(os.path.dirname(__file__)) + "/"

import logging
import os

output_dir = os.environ["WORKSPACE_DIR"]
ORCHESTRATOR_LOG_FILENAME = f"{output_dir}/log/orchestrator.log"
os.makedirs(os.path.dirname(f"{output_dir}/log/"), exist_ok=True)
if os.path.exists(ORCHESTRATOR_LOG_FILENAME):
    os.remove(ORCHESTRATOR_LOG_FILENAME)
logging.basicConfig(
    filename=ORCHESTRATOR_LOG_FILENAME,
    level=logging.INFO,
    filemode="w",
)


def read_config(config_file_path, instance_counts):
    modes = {}
    node_counts = {}
    hosts = []

    with open(config_file_path, "r") as file:
        data = json.load(file)

    loop = data.get("loop", {})
    ssh_config = data["ssh_config"]
    schd_addr = data["Scheduler"]["address"]

    rag_info = data["RAG"]
    for r in rag_info:
        component = r["name"].strip()
        count = r["num_instances"]
        mode = r["mode"].strip()
        if mode not in MODE_TYPES:
            raise ValueError(f"Invalid mode type: {mode}")
        node_counts[component] = count
        modes[component] = mode
        address_data = r["address"]
        component_count = instance_counts[component] * count
        if isinstance(address_data, str):
            hosts.extend([r["address"]] * component_count)
        elif isinstance(address_data, list) and all(
            isinstance(address, str) for address in address_data
        ):
            # Assign addresses in a round-robin fashion
            for i in range(component_count):
                hosts.append(address_data[i % len(address_data)])
        else:
            raise ValueError(
                "The address data is neither a string nor a list of strings."
            )

    return (node_counts, modes, schd_addr, hosts, ssh_config, loop)


def create_dill_file(data):
    with NamedTemporaryFile(delete=False) as temp_file:
        dill.dump(data, temp_file)
        return temp_file.name


def start_process(host, script, data, *args, **kwargs):
    global file_num
    logging.info(f"Starting process on host: {host}")
    if "ssh_config" in kwargs:
        ssh_config = kwargs["ssh_config"]
        client = SSHClient(
            host, user=ssh_config["user"], password=ssh_config["password"]
        )
    else:
        client = SSHClient(host)

    if "server_script" in kwargs:
        server_script = kwargs["server_script"].strip()

    loop = kwargs.get("loop") or {}
    loop_args = []
    if loop and "iterations" in loop:
        loop_args.append(str(loop["iterations"]))
    if loop and "end_condition" in loop:
        ec = loop["end_condition"]
        loop_args.append(f'"{ec}"' if " " in str(ec) else str(ec))

    file_path = f"tmp/config{file_num}.dill"
    file_num += 1
    client.copy_file(create_dill_file(data), file_path)

    command = f"python3 {script} {file_path} {' '.join(arg for arg in args)} {' '.join(loop_args)} &"

    if server_script:
        command = server_script + " && " + command

    logging.info(f"Running command: {command}")
    client.run_command(command, use_pty=False)


def kill_processes(script, host, *args, **kwargs):
    if "ssh_config" in kwargs:
        ssh_config = kwargs["ssh_config"]
        client = SSHClient(
            host, user=ssh_config["user"], password=ssh_config["password"]
        )
    else:
        client = SSHClient(host)

    kill_command = f"""
    keyword="{script}"
    ps aux | grep "$keyword" | grep -v "grep" | awk '{{print $2}}' | xargs -r kill -9
    """

    logging.info(f"Killing process: {kill_command}")
    client.run_command(kill_command, use_pty=False)


def start_servers(
    computation_graph,
    node_counts,
    modes,
    schd_addr,
    hosts,
    ssh_config,
    loop,
    server_script=None,
):
    """
    Start the scheduler and nodes on the specified hosts.
    Args:
        computation_graph (list): The computation graph to be executed.
        node_counts (dict): Dictionary mapping node types to their counts.
        modes (dict): Dictionary mapping node types to their modes.
        hosts (list): List of hostnames for the nodes.
        ssh_config (dict): SSH configuration for connecting to the nodes.
        loop (dict | None): Conditions for pipeline recurrence (iterations, end condition)
        server_script (str, optional): server setup script. Defaults to None.
    """
    print(f"=== Logs are being written to {ORCHESTRATOR_LOG_FILENAME} ===")
    kill_processes("scheduler.py", schd_addr, ssh_config=ssh_config)
    start_process(
        schd_addr,
        f"{script_dir}scheduler.py",
        computation_graph,
        modes,
        str(len(hosts)),
        ssh_config=ssh_config,
        loop=loop,
        server_script=server_script,
    )
    node_index = 0
    instantiated_ids = set()
    for h in hosts:
        kill_processes("node.py", h, ssh_config=ssh_config)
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
                    schd_addr,
                    ssh_config=ssh_config,
                    server_script=server_script,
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


def get_obj_id_modes(computation_graph, modes):
    mode_dict = {
        node["calling_obj_id"]: modes[node["calling_class"]]
        for node in computation_graph
    }
    return shlex.quote(json.dumps(mode_dict).replace('"', '\\"'))


def run(computation_graph, config_path, server_script=None):
    """
    Run the orchestration process.
    Args:
        computation_graph (list): The computation graph to be executed.
        config_path (str): Path to the RAG configuration file.
        hosts (list, optional): List of hostnames for the nodes. Defaults to None.
        server_script (str, optional): server setup script. Defaults to None.
    """
    if config_path is None:
        raise ValueError("A configuration path must be provided")

    (
        node_counts,
        modes,
        schd_addr,
        hosts,
        ssh_config,
        loop,
    ) = read_config(
        config_path,
        compute_calling_class_counts(computation_graph),
    )

    if len(hosts) <= 0:
        raise ValueError("At least one node must be provided")
    logging.info(f"all hosts: {hosts}")
    start_servers(
        computation_graph,
        node_counts,
        get_obj_id_modes(computation_graph, modes),
        schd_addr,
        hosts,
        ssh_config,
        loop,
        server_script=server_script,
    )
