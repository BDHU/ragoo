from typing import List, Mapping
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

import ragoo
from ragoo.optimize.optimizer import (dry_optimize,
                                      optimize,
                                      OptimizationConfig,
                                      ClusterConfig,
                                      assign_ip_to_node)
from ragoo import Node

ORCHESTRATOR_LOG_FILENAME = f"{output_dir}/log/orchestrator.log"
os.makedirs(os.path.dirname(f"{output_dir}/log/"), exist_ok=True)
if os.path.exists(ORCHESTRATOR_LOG_FILENAME):
    os.remove(ORCHESTRATOR_LOG_FILENAME)
logging.basicConfig(
    filename=ORCHESTRATOR_LOG_FILENAME,
    level=logging.INFO,
    filemode="w",
)


def rag_config(
    num_rag_instances: Mapping[str, int],
    optimization_config: OptimizationConfig,
    cluster_config: ClusterConfig,
    do_optimization: bool = True,
):
    """Configure the RAG components for the orchestrator.
    """
    # 1. get the number of RAG components in the graph
    total_instances = sum([v for _, v in num_rag_instances.items()])
    if total_instances != len(optimization_config.dependency_graph) or total_instances != optimization_config.num_rag_components:
        print(f"total_instances: {total_instances}, len(dependency_graph): {len(optimization_config.dependency_graph)}, num_rag_components: {optimization_config.num_rag_components}")
        raise ValueError(
            "The number of RAG components in the graph does not match the optimization configuration."
        )
    
    # 2. Perform optimization to get configuration for the RAG pipeline
    # TODO construct dependency graph from the Node object

    if do_optimization:
        optimizer_result = optimize(config=optimization_config)
    else:
        optimizer_result = dry_optimize(config=optimization_config)

    # 3. Assign ip address/ports to each RAG component
    # Get List[NodeConfig]
    # TODO specify co-locating config
    rag_configurations = assign_ip_to_node(
        rag_configs=optimizer_result['node_details'],
        ip_address_pool=cluster_config.ip_addresses,
        total_nodes=optimizer_result['total_resources_used'],
        vllm_ports=cluster_config.vllm_ports_per_ip,
    )
    return rag_configurations
    


def setup_config(
    config_file_path,
    instance_counts,
    do_optimization=True,
):

    with open(config_file_path, "r") as file:
        data = json.load(file)

    # Read global config
    loop = data.get("loop", {})
    ssh_config = data["ssh_config"]
    schd_addr = data["Scheduler"]["address"]
    config_name = data['name']
    total_batch_size = data.get("total_batch_size")
    dependency_graph = data.get("dependency_graph")
    max_nodes = data.get("max_nodes")
    num_gpus = data.get("num_gpus")
    ip_address_pool = data.get("ip_address_pool")
    vllm_ports_per_ip = data.get("vllm_ports_per_ip", None)
    rag_info = data["RAG"]
        
    # make OptimizationConfig
    optim_config = OptimizationConfig(
        name=config_name,
        dependency_graph={int(k):v for k, v in dependency_graph.items()},
        base_latencies=[r.get("base_latency") for r in rag_info],
        fixed_latencies=[r.get("fixed_latency", 0) for r in rag_info],
        batch_size_dependent=[r.get("batch_size_dependent") for r in rag_info],
        minimum_resources=[r.get("minimum_resource") for r in rag_info],
        maximum_resources=[r.get("maximum_resource") for r in rag_info],
        total_batch_size=total_batch_size,
        max_nodes=max_nodes,
        num_gpus=num_gpus,
        workload_types=[r.get("workload_type") for r in rag_info],
        user_specified_batch_sizes=[r.get('batch_size') if 'batch_size' in r else None for r in rag_info],
    )
    
    # make ClusterConfig
    cluster_config = ClusterConfig(
        name="",
        ip_addresses=ip_address_pool,
        vllm_ports_per_ip=vllm_ports_per_ip,
    )
    
    rag_configurations = rag_config(
        num_rag_instances=instance_counts,
        optimization_config=optim_config,
        cluster_config=cluster_config,
        do_optimization=do_optimization,
    )
    
    print(rag_configurations)
    
    # convert the rag_configurations to the format expected by the orchestrator
    modes = {}
    node_counts = {}
    hosts = {}
    batch_sizes = {}
    max_delays = {}
    vllm_ports = {}
    
    for rag_configuration in rag_configurations:
        node_index = rag_configuration.node_index
        node_ip = rag_configuration.ip_address
        node_batch_size = rag_configuration.batch_size
        node_max_delay = rag_configuration.max_delay
        vllm_port = rag_configuration.vllm_port
        assert(rag_configuration.resources == 1), f"Node index {node_index}resources should be 1, found {rag_configuration.resources}. This is not supported by the orchestrator."
        def get_node_name(node_index):
            for r in rag_info:
                if r.get("id") == node_index:
                    return r["name"].strip()
            raise ValueError(f"Unable to find node name for index {node_index}")
        component = get_node_name(node_index)
        # Initialize the component counter if not exists, or increment it
        if component not in node_counts: node_counts[component] = 1
        else: node_counts[component] += 1
        
        def get_mode(node_index):
            for r in rag_info:
                if r.get("id") == node_index:
                    mode = r["mode"].strip()
                    if mode not in MODE_TYPES:
                        raise ValueError(f"Invalid mode type: {mode}")
                    return mode
            raise ValueError(f"Unable to find mode for node index {node_index}")
        modes[component] = get_mode(node_index)
        
        if component not in hosts: hosts[component] = [node_ip]  # Initialize the list of hosts for this component
        else: hosts[component].append(node_ip)  # Append the IP address to the existing list of hosts for this component
        
        if component not in batch_sizes: batch_sizes[component] = [node_batch_size]
        else: batch_sizes[component].append(node_batch_size)  # Append the batch size for this component 
        
        if component not in max_delays: max_delays[component] = [node_max_delay]
        else: max_delays[component].append(node_max_delay)
        
        if component not in vllm_ports: vllm_ports[component] = [vllm_port]
        else: vllm_ports[component].append(vllm_port)
    return (
        schd_addr,
        ssh_config,
        loop,
        node_counts,
        modes,
        hosts,
        batch_sizes,
        max_delays,
        vllm_ports,
    )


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
    
    
def start_node_worker(host, script, data, *args, **kwargs):
    """This function is only responsible for starting a node worker process on the specified host.
    """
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
    
    node_id = kwargs.get("node_id")

    command = f"NODE_ID={node_id} python3 {script} {file_path} {' '.join(arg if isinstance(arg, str) else str(arg) for arg in args)} {' '.join(loop_args)} &"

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
    batch_sizes=None,
    max_delays=None,
    vllm_ports=None,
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
        str(sum(len(host_list) for host_list in hosts.values())),
        # str(len(hosts)),
        ssh_config=ssh_config,
        loop=loop,
        server_script=server_script,
    )
    node_index = 0
    instantiated_ids = set()
    for component_name, host_ips in hosts.items():
        for h in host_ips:
            kill_processes("node.py", h, ssh_config=ssh_config)
    
    for node in computation_graph:
        node_type = node["calling_class"]
        obj_id = node["calling_obj_id"]
        if obj_id not in instantiated_ids and node_type in node_counts:
            instantiated_ids.add(obj_id)
        
            count = node_counts[node_type]
            host = hosts[node_type]
            print("I think here is the problem")
            print(node_type)
            print(host)
            assert(len(host) == count), f"Mismatch in the number of hosts ({len(host)}) and node count ({count}) for {node_type}. Please check your configuration."
            batch_size = batch_sizes[node_type]
            assert(len(batch_size) == count), f"Mismatch in the number of batch sizes ({len(batch_size)}) and node count ({count}) for {node_type}. Please check your configuration."
            max_delay = max_delays[node_type]
            assert(len(max_delay) == count), f"Mismatch in the number of max delays ({len(max_delay)}) and node count ({count}) for {node_type}. Please check your configuration."
            vllm_port = vllm_ports[node_type]
            assert(len(vllm_port) == count), f"Mismatch in the number of vllm ports ({len(vllm_port)}) and node count ({count}) for {node_type}. Please check your configuration."
            
            for i in range(count):
                start_node_worker(
                    host[i],
                    # args starts
                    f"{script_dir}node.py",
                    node,
                    schd_addr,
                    batch_size[i],
                    max_delay[i],
                    vllm_port[i] if isinstance(vllm_port[i], int) else -1,
                    ssh_config=ssh_config,
                    server_script=server_script,
                    node_id=node_index,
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


def run(computation_graph, config_path, server_script=None, do_optimization=True):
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
        schd_addr,
        ssh_config,
        loop,
        node_counts,
        modes,
        hosts,
        batch_sizes,
        max_delays,
        vllm_ports,
    ) = setup_config(
        config_path,
        compute_calling_class_counts(computation_graph),
        do_optimization=do_optimization,
    )

    if len(hosts) <= 0:
        raise ValueError("At least one node must be provided")
    logging.info(f"all hosts: {hosts}")
    start_servers(
        computation_graph=computation_graph,
        node_counts=node_counts,
        modes=get_obj_id_modes(computation_graph, modes),
        schd_addr=schd_addr,
        hosts=hosts,
        ssh_config=ssh_config,
        loop=loop,
        batch_sizes=batch_sizes,
        max_delays=max_delays,
        vllm_ports=vllm_ports,
        server_script=server_script,
    )
