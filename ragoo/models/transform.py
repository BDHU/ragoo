import pandas as pd
import ast
import os
import sys
import numpy as np

sys.path.append(os.environ["WORKSPACE_DIR"])


def run_to_nparray(run):
    """
    Convert a run to a numpy array.
    """
    partial_step = len(run.node_times)
    return np.array(
        [
            run.initial_query_length,
            run.max_intermediate_query_length[:-1],
            partial_step,
            run.node_times[:-1],
            sum(run.node_times),
            run.min_nodes_remaining,
            run.max_nodes_remaining,
        ]
    )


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

        for i, time in enumerate(node_times[:-1]):
            partial_step = i + 1
            sum_time_so_far += time

            expanded_rows.append(
                {
                    "initial_query_length": initial_query_length,
                    "max_intermediate_query_length": max_intermediate_query_length[i],
                    "partial_step": partial_step,
                    "node_time": time,
                    "sum_time_so_far": sum_time_so_far,
                    "min_nodes_remaining": min_nodes - partial_step,
                    "max_nodes_remaining": max_nodes - partial_step,
                    "time_left": total_time - sum_time_so_far,
                }
            )

    expanded_df = pd.DataFrame(expanded_rows)
    expanded_df = expanded_df.sample(frac=1).reset_index(drop=True)
    expanded_df.to_csv("expanded_pipeline_data.csv", index=False)


if __name__ == "__main__":
    main()
