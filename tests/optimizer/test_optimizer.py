import sys, os, time

sys.path.append(os.environ['WORKSPACE_DIR'])

import ragoo
from ragoo.optimize.optimizer import optimize, OptimizationConfig

def test_optimizer():
    """
    Test the Optimizer class to ensure it can be instantiated and used correctly.
    """
    start = time.time()
    optimizer_config = OptimizationConfig(
        num_rag_components=6,
        total_batch_size=100,  # Total batch size for the optimization problem
        num_nodes=4,
        # latency in ms
        components_latencies=[
            0.05,  # LangchainChroma
            0.0003,  # LangchainAugmenter
            0.0035,  # GenChatOpenAI
            0.0035,  # TransformChatOpenAI
            0.0035,  # GenChatOpenAI
            0.04   # MyDuckDuckSearchResults
        ],
        is_linear=[
            True,   # LangchainChroma (linear scaling)
            False,   # LangchainAugmenter (linear scaling)
            False,  # GenChatOpenAI (constant latency)
            False,  # TransformChatOpenAI (constant latency)
            False,  # GenChatOpenAI (constant latency)
            False,    # MyDuckDuckSearchResults (linear scaling)
        ]
    )

    _ = optimize(config=optimizer_config)
    end = time.time()
    print(f"Optimizer test completed in {end - start:.2f} seconds")
    
if __name__ == "__main__":
    """
    Entry point for running the optimizer test.
    """
    test_optimizer()