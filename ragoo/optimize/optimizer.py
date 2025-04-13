from typing import List, Mapping, Any
import numpy as np
from dataclasses import dataclass
import gurobipy as gp
from gurobipy import GRB
import copy
import random

from ragoo import Node


WORKLOAD_TYPES = [
    "CPU",  # CPU intensive tasks
    "light",  # Light tasks, can be processed quickly
    "GPU",  # GPU intensive tasks
]

DEFAULT_MAX_DELAY = {
    "CPU": 0.2,  # Default max delay for CPU workloads
    "light": 0.02,  # Default max delay for light workloads
    "GPU": 0.2,  # Default max delay for GPU workloads
}

def get_default_max_delay(workload_type: str):
    """
    Get the default max delay for the specified workload type.
    """
    if workload_type in DEFAULT_MAX_DELAY:
        return DEFAULT_MAX_DELAY[workload_type]
    else:
        raise ValueError(f"Invalid workload type: {workload_type}. Valid types are: {WORKLOAD_TYPES}")

def valid_workload_type(workload_type):
    """
    Validate the workload type against the predefined types.
    """
    if isinstance(workload_type, str) and workload_type in WORKLOAD_TYPES:
        return True
    elif isinstance(workload_type, list) and all(wt in WORKLOAD_TYPES for wt in workload_type):
        return True
    else:
        return False

@dataclass
class NodeConfig:
    node_index: int
    # name: str # Name of the RAG Component
    ip_address: str # IP address assigned to the node
    batch_size: int # Optimal batch size
    max_delay: float # Maximum delay for the queued requests
    resources: int # Resources allocated to the node, default to 1
    vllm_port: int = None # Port for VLLM, default to None
    

def assign_ip_to_node(
    rag_configs: List[Mapping[str, Any]],
    ip_address_pool: List[str],
    total_nodes: int,   # total_nodes represents the number of VIRTUAL nodes, not physical nodes
    vllm_ports: Mapping[str, int] = None,
) -> List[NodeConfig]:
    # Mapping from IP address to workload types
    # Once an IP is taken up by A GPU workload, only CPU or light workloads can be assigned to it
    # Once an IP is taken up by a CPU workload, it can only be assigned to other GPU or light workloads
    # Once an IP is taken up by a light workload, it can be assigned to any other workload type
    ip_to_workload_types = {ip:set() for ip in ip_address_pool} # Initialize with empty workload types for each IP address
    
    # ip_to_rags = {ip:[] for ip in ip_address_pool}     # Mapping from RAG component to IP address
    
    rag_configs = copy.deepcopy(rag_configs) # Make a deep copy to avoid mutating the original input 
    
    # Keep track in case we need to assign leftover resources
    for rag_config in rag_configs:
        rag_config['unallocated_resources'] = rag_config.get('resources') # Initialize unallocated resources for each RAG component
    
    node_configs = []
    configured_num = 0
    for rag_config in rag_configs:
        rag_index = rag_config['node_index']
        rag_batch_size = rag_config['batch_size']
        rag_resources = rag_config['resources']
        single_rag_batch_size = int(rag_batch_size / rag_resources)
        rag_workload_type = rag_config.get('workload_type') # Default to CPU if not specified
        
        # Allocate IP addresses to the RAG components in case it needs
        # multiple nodes
        for _ in range(rag_resources):
            for i, ip in enumerate(ip_address_pool):
                ip_workload_types = ip_to_workload_types[ip]
                # 2. if the ip has CPU only workload
                if rag_workload_type == "CPU" and "CPU" not in ip_workload_types:
                    if rag_config['unallocated_resources'] <= 0:
                        break
                    # Allow CPU to be assigned to an IP without CPU workload yet
                    ip_to_workload_types[ip].add(rag_workload_type)
                    rag_config['unallocated_resources'] -= 1
                    node_configs.append(
                        NodeConfig(
                            node_index=rag_index,
                            ip_address=ip,
                            batch_size=single_rag_batch_size,
                            max_delay=get_default_max_delay('CPU'), # TODO will adjust this
                            resources=1, # Each node gets 1 resource unit
                        )
                    )
                    configured_num += 1
                # 3. if the ip has GPU workload, only allow CPU or light workloads
                elif rag_workload_type == "GPU":
                    if rag_config['unallocated_resources'] <= 0:
                        break

                    # Allow GPU to be assigned to an IP with CPU or light workload
                    # TODO for now, just assign ports on FIFO basis
                    ip_to_workload_types[ip].add(rag_workload_type)
                    if vllm_ports is not None:
                        available_vllm_ports = vllm_ports.get(ip, [])
                        while len(available_vllm_ports) > 0 and rag_config['unallocated_resources'] > 0:
                            # print(f"ip: {ip}, available_vllm_ports: {available_vllm_ports}")
                            vllm_port = None
                            if len(available_vllm_ports) > 0:
                                vllm_port = available_vllm_ports.pop(0)
                                rag_config['unallocated_resources'] -= 1
                                node_configs.append(
                                    NodeConfig(
                                        node_index=rag_index,
                                        ip_address=ip,
                                        batch_size=single_rag_batch_size,
                                        max_delay=get_default_max_delay('GPU'), # TODO will adjust this
                                        resources=1, # Each node gets 1 resource unit
                                        vllm_port=vllm_port,
                                    )
                                )
                                configured_num += 1
                    else:
                        raise NotImplementedError("vllm_ports is not provided, cannot assign GPU workloads")
                    # break
                elif rag_workload_type == "light":
                    if rag_config['unallocated_resources'] <= 0:
                        break
                    # Allow light workload to be assigned to any IP
                    ip = random.choice(ip_address_pool) # TODO: lightweight can be placed anywhere
                    ip_to_workload_types[ip].add(rag_workload_type)
                    rag_config['unallocated_resources'] -= 1
                    node_configs.append(
                        NodeConfig(
                            node_index=rag_index,
                            ip_address=ip,
                            batch_size=single_rag_batch_size,
                            max_delay=get_default_max_delay('light'), # TODO will adjust this
                            resources=1, # Each node gets 1 resource unit
                        )
                    )
                    configured_num += 1
                    # break
                if rag_config['unallocated_resources'] <= 0:
                    break
        
    # assign leftovers if there are any resources left for this RAG component
    for rag_config in rag_configs:
        rag_index = rag_config['node_index']
        rag_batch_size = rag_config['batch_size']
        resources = rag_config['resources']
        unallocated_resources = rag_config['unallocated_resources']
        single_rag_batch_size = int(rag_batch_size / rag_resources)
        rag_workload_type = rag_config.get('workload_type', 'CPU') # Default to CPU if not specified
        
        # Allocate IP addresses to the RAG components in case it needs
        # multiple nodes
        for _ in range(unallocated_resources):
            # randomly pick an IP address from the pool to assign the leftover resources
            ip = random.choice(ip_address_pool)
            if rag_workload_type == "light":
                max_delay = get_default_max_delay('light') # Light workloads can be assigned to any IP, use a lower max delay
            elif rag_workload_type == "GPU":
                max_delay = get_default_max_delay('GPU') # GPU workloads can be assigned to any IP, use a lower max delay
            elif rag_workload_type == "CPU":
                max_delay = get_default_max_delay('CPU')
            else:
                raise ValueError(f"Invalid workload type: {rag_workload_type}. Valid types are: {WORKLOAD_TYPES}")
            
            node_configs.append(
                NodeConfig(
                    node_index=rag_index,
                    ip_address=ip,
                    batch_size=single_rag_batch_size,
                    max_delay=max_delay, # TODO will adjust this
                    resources=1, # Each node gets 1 resource unit
                )
            )
            configured_num += 1
            
    if configured_num != total_nodes:
        raise ValueError(
            f"Failed to configure the expected number of nodes. "
            f"Configured {configured_num} nodes, but expected {total_nodes}. "
            f"Please check the RAG configurations and the IP address pool."
        )
    
    return node_configs
            

@dataclass
class OptimizationConfig:
    """
    Configuration for the optimization problem.
    """
    name: str # name of the optimization problem
    dependency_graph: dict # adjacency list representing the dependency graph
    base_latencies: list # base latencies to process one request for each component
    fixed_latencies: list # fixed latencies to process one batch for each component
    batch_size_dependent: list # boolean array indicating if the component is batch size dependent
    minimum_resources: list # minimum resources required for each component
    maximum_resources: list # maximum resources available for each component
    total_batch_size: int # maximum batch size the total amount of requests in the RAG pipeline
    max_nodes: int # number of nodes/machines available for processing
    num_gpus: int # number of GPUs available for processing
    workload_types: list[str] | str # workload types for each node, can be a single type or a list of types
    user_specified_batch_sizes: list[int] # user specified batch sizes for each node, if optimization is used this will be ignored

    def __post_init__(self):
        for fixed_lat, b_d in zip(self.fixed_latencies, self.batch_size_dependent):
            if fixed_lat > 0 and b_d:
                raise ValueError("Batch size dependent nodes cannot have fixed latencies.")
            if sum(self.minimum_resources) > self.max_nodes:
                raise ValueError("The total minimum resources exceed the maximum resources available.")
        self.num_rag_components = len(self.dependency_graph)
        
@dataclass
class RAGConfig:
    """
    Configuration for the RAG pipeline.
    """
    name: str

@dataclass
class ClusterConfig:
    """
    Configuration for the cluster where the RAG pipeline will be deployed.
    """
    name: str
    ip_addresses: list[str] # List of IP addresses for the cluster nodes
    vllm_ports_per_ip: Mapping[str, int] = None # Mapping from IP address to vLLM port
        
def build_optimizer_dependency(
    graph: Node
):
    """Build dependency for the optimizer from a Node object.
    """
    raise NotImplementedError(
        "The function `build_optimizer_dependency` is not implemented yet. "
        "This function should convert a Node object to a dependency graph for the optimizer."
    )
    
def dry_optimize(config: OptimizationConfig):
    """This function does not actually perform any optimizations,
    Just use whatever the user provides.
    TODO: No replicated instances support for now
    """
    num_nodes = config.num_rag_components
    user_specified_batch_sizes = config.user_specified_batch_sizes
    assert(len(user_specified_batch_sizes) == num_nodes)

    return {
        "optimal_throughput": -1,
        "all_elements_processed": -1,
        "time_to_process_all_elements": -1,
        "total_resources_used": num_nodes,
        "node_details":[
            {
                "node_index": i,
                "batch_size": user_specified_batch_sizes[i],
                "resources": 1,
                "proc_time": -1,
                "throughput": -1,
                'workload_type': (
                    config.workload_types[i] if isinstance(config.workload_types, str) 
                    else config.workload_types[i] if i < len(config.workload_types) else None
                )
            }
            for i in range(num_nodes)
        ],
    }
    
def optimize(config: OptimizationConfig):
    # Create a new model
    model = gp.Model(config.name)
    # model = gp.Model("DAG_Resource_Optimization_Mixed_Processing")

    # DAG structure - represented as adjacency list (predecessors)
    dag = config.dependency_graph
    # dag = {
    #     0: [],  # Source node (no predecessors)
    #     1: [0],  # Node 1 depends on node 0
    #     2: [1],  # Node 2 depends on node 0
    #     3: [2],  # Node 3 depends on node 2
    #     4: [3],  # Node 4 depends on node 2
    #     5: [4],  # Sink node depends on node 3
    # }

    # Number of nodes
    num_nodes = config.num_rag_components
    
    num_gpus = config.num_gpus

    # Base processing time per element for each node (seconds)
    # For file-dependent nodes
    # t_base = [2, 5, 4, 8, 6, 25]
    t_base = config.base_latencies

    # Fixed processing time (seconds)
    # For nodes with constant processing time (independent of batch size)
    # t_fixed = [0, 0, 15, 0, 0, 0]  # Node 2 has fixed processing time of 15 seconds
    t_fixed = config.fixed_latencies

    # Flag to indicate if node processing time depends on number of elements (True) or is constant (False)
    # batch_size_dependent = [True, True, False, True, True, True]
    batch_size_dependent = config.batch_size_dependent

    # Minimum resources per node (integer)
    # r_min = [1, 1, 1, 1, 1, 1]
    r_min = config.minimum_resources

    # Maximum resources per node (integer)
    # r_max = [15, 15, 15, 15, 15, 15]
    r_max = config.maximum_resources

    # Total available resources (integer)
    # R_total = 20
    R_total = config.max_nodes

    # Maximum number of elements
    # max_batch_size = 100
    max_batch_size = config.total_batch_size

    # Variables
    # ------------------------------
    # Number of elements processed by each node (integer variables)
    f = {}
    for i in range(num_nodes):
        f[i] = model.addVar(
            vtype=GRB.INTEGER, lb=1, ub=max_batch_size, name=f"elements_{i}"
        )

    # Resources allocated to each node (integer variables)
    r = {}
    for i in range(num_nodes):
        r[i] = model.addVar(
            vtype=GRB.INTEGER, lb=r_min[i], ub=r_max[i], name=f"resources_{i}"
        )

    # Processing time for each node (seconds)
    proc_time = {}
    for i in range(num_nodes):
        proc_time[i] = model.addVar(lb=0, name=f"proc_time_{i}")

    # Throughput of each node (elements/second)
    throughput = {}
    for i in range(num_nodes):
        throughput[i] = model.addVar(lb=0, name=f"throughput_{i}")

    # Overall system throughput (limited by the slowest node)
    system_throughput = model.addVar(lb=0, name="system_throughput")

    # Update model to integrate the new variables
    model.update()

    # Constraints
    # ------------------------------
    # Total resource constraint
    model.addConstr(
        gp.quicksum(r[i] for i in range(num_nodes)) <= R_total, "resource_limit"
    )

    # File conservation constraints (a node can't process more elements than its predecessors)
    for node, predecessors in dag.items():
        if predecessors:  # If the node has predecessors
            for pred in predecessors:
                model.addConstr(f[node] <= f[pred], f"file_flow_{pred}_to_{node}")

    # Calculate processing time based on node type
    for i in range(num_nodes):
        if batch_size_dependent[i]:
            # File-dependent processing time: t_i(f_i, r_i) = t_base_i * f_i / r_i
            model.addConstr(proc_time[i] * r[i] == t_base[i] * f[i], f"proc_time_calc_{i}")
        else:
            # Fixed processing time (only depends on resources): t_i(r_i) = t_fixed_i / r_i
            model.addConstr(proc_time[i] * r[i] == t_fixed[i], f"proc_time_calc_{i}")

        # Calculate throughput: throughput_i = f_i / proc_time_i
        model.addConstr(throughput[i] * proc_time[i] == f[i], f"throughput_calc_{i}")

    # System throughput is limited by the minimum throughput across all nodes
    for i in range(num_nodes):
        model.addConstr(system_throughput <= throughput[i], f"min_throughput_{i}")

    # Objective: Maximize the overall system throughput
    model.setObjective(system_throughput, GRB.MAXIMIZE)

    # Set Gurobi parameters
    model.Params.TimeLimit = 300  # Set a time limit (seconds)
    model.Params.MIPGap = 0.01  # Set a gap tolerance

    # Solve the model
    try:
        model.optimize()

        # Print solution
        if model.Status == GRB.OPTIMAL or model.Status == GRB.TIME_LIMIT:
            print(f"Optimal system throughput: {system_throughput.X:.4f} elements/second")
            print("\nSolution details:")
            print("Node\tType\t\tBatch Size\tResources\tProc Time\tThroughput")
            print("-" * 75)
            for i in range(num_nodes):
                node_type = "Size-dependent" if batch_size_dependent[i] else "Fixed time"
                print(
                    f"{i}\t{node_type}\t{int(f[i].X)}\t{int(r[i].X)}\t\t{proc_time[i].X:.2f}\t\t{throughput[i].X:.4f}"
                )

            print("\nTotal resources used:", sum(int(r[i].X) for i in range(num_nodes)))
            print(
                f"Time to process all {int(f[0].X)} elements: {int(f[0].X)/system_throughput.X:.2f} seconds"
            )

            # Identify bottleneck nodes
            print("\nBottleneck nodes:")
            for i in range(num_nodes):
                if abs(throughput[i].X - system_throughput.X) < 0.01:
                    print(f"Node {i} (throughput = {throughput[i].X:.4f})")

            # Resource distribution analysis
            print("\nResource Distribution:")
            total_used = sum(int(r[i].X) for i in range(num_nodes))
            print(
                f"Used: {total_used}/{R_total} resource units ({total_used/R_total*100:.1f}%)"
            )
            
            return {
                "optimal_throughput": system_throughput.X,
                "all_elements_processed": int(f[0].X),
                "time_to_process_all_elements": int(f[0].X) / system_throughput.X,
                "total_resources_used": total_used,
                "node_details":[
                    {
                        "node_index": i,
                        "batch_size": int(f[i].X),
                        "resources": int(r[i].X),
                        "proc_time": proc_time[i].X,
                        "throughput": throughput[i].X,
                        'workload_type': (
                            config.workload_types[i] if isinstance(config.workload_types, str) 
                            else config.workload_types[i] if i < len(config.workload_types) else None
                        )
                    }
                    for i in range(num_nodes)
                ],
            }
        else:
            print("No optimal solution found. Status code:", model.Status)
            return None

    except gp.GurobiError as e:
        print(f"Gurobi error: {e}")
        return None