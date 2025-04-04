import cvxpy as cp
import numpy as np
from dataclasses import dataclass


@dataclass
class OptimizationConfig:
    """
    Configuration for the optimization problem.
    """
    num_rag_components: int # total number of RAG components
    total_batch_size: int # maximum batch size the total amount of requests in the RAG pipeline
    num_nodes: int # number of nodes/machines available for processing
    components_latencies: np.ndarray # processing latency for each component
    is_linear: np.ndarray # boolean array indicating if the component is linear or constant in terms of scaling
    
    

def optimize(
    config: OptimizationConfig
):
    # Parameters
    N = config.num_rag_components # Number of components
    x = config.total_batch_size # Total batch size
    M = config.num_nodes # Total machines available

    # Component characteristics (example values)
    # Components 0 and 1 are linear, component 2 is constant
    c = np.array(config.components_latencies)  # Processing costs
    is_linear = np.array(config.is_linear)  # Scaling type

    # Decision variables
    b = cp.Variable(N, integer=True) # Batch sizes
    m = cp.Variable(N, integer=True) # Machine allocations
    z = cp.Variable() # Auxiliary variable for min-max

    # Constraints
    constraints = [
    cp.sum(b) == x, # Total batch size constraint
    cp.sum(m) <= M, # Total machines constraint
    b >= 1, # Minimum batch size
    m >= 1, # At least one machine per component
    ]

    # Processing time constraints
    for i in range(N):
        if is_linear[i]:
            constraints.append(c[i] * b[i] / m[i] <= z)
        else:
            constraints.append(c[i] / m[i] <= z)

    # Objective
    objective = cp.Minimize(z)

    # Solve the problem
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.GLPK_MI)

    print(f"Status: {problem.status}")
    print(f"Optimal value: {problem.value}")
    print(f"Batch allocation: {b.value}")
    print(f"Machine allocation: {m.value}")