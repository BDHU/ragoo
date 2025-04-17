import pandas as pd
import ast
import os
import sys
import numpy as np

sys.path.append(os.environ["WORKSPACE_DIR"])


def run_to_nparray(run):
    partial_step = len(run.node_times)
    last_node_time = run.node_times[-1] if partial_step else 0
    sum_node_time = sum(run.node_times) if partial_step else 0

    return np.array(
        [
            run.initial_query_length,
            run.max_intermediate_query_length[-1],
            last_node_time,
            sum_node_time,
            run.min_nodes_remaining,
            run.max_nodes_remaining,
        ],
        dtype=np.float32,
    ).reshape(1, -1)


def runs_to_np_batch(runs):
    arr = np.zeros((len(runs), 6), dtype=np.float32)  # 6 features
    for i, run in enumerate(runs):
        partial = len(run.node_times)
        arr[i, 0] = run.initial_query_length
        arr[i, 1] = (
            run.max_intermediate_query_length[-1]
            if run.max_intermediate_query_length
            else 0
        )
        arr[i, 2] = run.node_times[-1] if partial else 0
        arr[i, 3] = sum(run.node_times) if partial else 0
        arr[i, 4] = run.min_nodes_remaining
        arr[i, 5] = run.max_nodes_remaining
    return arr


def main():
    df = pd.read_csv("pipeline_data.csv")
    df["node_times"] = df["node_times"].apply(ast.literal_eval)
    df["max_intermediate_query_length"] = df["max_intermediate_query_length"].apply(
        ast.literal_eval
    )

    expanded_rows = []
    for _, row in df.iterrows():
        initial_query_length = row["initial_query_length"]
        max_intermediate_query_length = row["max_intermediate_query_length"]
        node_times = row["node_times"]

        total_time = sum(node_times)
        min_nodes = row["min_nodes"]
        max_nodes = row["max_nodes"]
        sum_time_so_far = 0.0

        for partial_step, time in enumerate(node_times):
            expanded_rows.append(
                {
                    "initial_query_length": initial_query_length,
                    "max_intermediate_query_length": max_intermediate_query_length[
                        partial_step
                    ],
                    "node_time": time,
                    "sum_time_so_far": sum_time_so_far,
                    "min_nodes_remaining": min_nodes - partial_step,
                    "max_nodes_remaining": max_nodes - partial_step,
                    "time_left": total_time - sum_time_so_far,
                }
            )

            sum_time_so_far += time

    expanded_df = pd.DataFrame(expanded_rows)
    expanded_df.to_csv("expanded_pipeline_data.csv", index=False)


if __name__ == "__main__":
    main()
