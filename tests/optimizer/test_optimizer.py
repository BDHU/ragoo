import sys, os, time

sys.path.append(os.environ['WORKSPACE_DIR'])

import ragoo
from ragoo.optimize.optimizer import optimize, OptimizationConfig, WORKLOAD_TYPES

def test_optimizer():
    """
    Test the Optimizer class to ensure it can be instantiated and used correctly.
    """
    start = time.time()
    optimizer_config = OptimizationConfig(
        name="DAG_Resource_Optimization_Mixed_Processing",
        dependency_graph={
            0: [],  # chroma
            1: [0],  # Augmenter
            2: [1],  # GenChatOpenAI
            3: [2],  # TransformChatOpenAI
            4: [3, 0],  # MyDuckDuckSearchResults
            5: [4],  # GenChatOpenAI
        },
        # base_latencies=[0.0053, 0.0003, 0.0035, 0.0035, 0.01, 0.0035],  # Base latencies for each node
        base_latencies=[5.3, 0.3, 3.5, 3.5, 10, 3.5],  # Base latencies for each node
        fixed_latencies=[0, 6, 12, 12, 0, 12],  # Fixed latencies for each node
        batch_size_dependent=[True, False, False, False, True, False],  # Whether the processing time depends on batch size
        minimum_resources=[1, 1, 1, 1, 1, 1],  # Minimum resources for each node
        max_resources=[11, 11, 11, 11, 11, 11],  # Maximum resources for each node
        total_batch_size=64,  # Total batch size for the optimization problem
        max_nodes=12,
        workload_types=["CPU", "light", "GPU", "GPU", 'light', 'GPU'],
    )

    _ = optimize(config=optimizer_config)
    end = time.time()
    print(f"Optimizer test completed in {end - start:.2f} seconds")


def demo():
    import gurobipy as gp
    from gurobipy import GRB
    
    # Create a new model
    model = gp.Model("DAG_Resource_Optimization_Mixed_Processing")

    # DAG structure - represented as adjacency list (predecessors)
    dag = {
        0: [],  # Source node (no predecessors)
        1: [0],  # Node 1 depends on node 0
        2: [1],  # Node 2 depends on node 0
        3: [2],  # Node 3 depends on node 2
        4: [3],  # Node 4 depends on node 2
        5: [4],  # Sink node depends on node 3
    }

    # Number of nodes
    num_nodes = len(dag)

    # Base processing time per element for each node (seconds)
    # For file-dependent nodes
    t_base = [2, 5, 4, 8, 6, 25]

    # Fixed processing time (seconds)
    # For nodes with constant processing time (independent of batch size)
    t_fixed = [0, 0, 15, 0, 0, 0]  # Node 2 has fixed processing time of 15 seconds

    # Flag to indicate if node processing time depends on number of elements (True) or is constant (False)
    batch_size_dependent = [True, True, False, True, True, True]

    # Minimum resources per node (integer)
    r_min = [1, 1, 1, 1, 1, 1]

    # Maximum resources per node (integer)
    r_max = [15, 15, 15, 15, 15, 15]

    # Total available resources (integer)
    R_total = 20

    # Maximum number of elements
    max_batch_size = 100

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
        else:
            print("No optimal solution found. Status code:", model.Status)

    except gp.GurobiError as e:
        print(f"Gurobi error: {e}")

if __name__ == "__main__":
    """
    Entry point for running the optimizer test.
    """
    test_optimizer()
    # demo()