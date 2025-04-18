import csv
import json
import os


class PipelineDataCollector:
    class _PipelineRunTracker:
        def __init__(self):
            self.initial_query_length = None
            self.last_node_time = None
            self.completion_time = None

            self.max_intermediate_query_length = []
            self.node_times = []

            self.min_nodes_remaining = None
            self.max_nodes_remaining = None

        def __str__(self):
            return f"PipelineRunTracker(initial_query_length={self.initial_query_length}, last_node_time={self.last_node_time}, completion_time={self.completion_time}, max_intermediate_query_length={self.max_intermediate_query_length}, node_times={self.node_times}, min_nodes_remaining={self.min_nodes_remaining}, max_nodes_remaining={self.max_nodes_remaining})"

        def to_dict(self, min_nodes, max_nodes):
            return {
                "initial_query_length": self.initial_query_length,
                "max_intermediate_query_length": self.max_intermediate_query_length,
                "node_times": json.dumps(self.node_times),
                "min_nodes": min_nodes,
                "max_nodes": max_nodes,
            }

    def __init__(self, file_path="/home/luis/ragoo/ragoo/models/pipeline_data.csv"):
        self._runs: dict = {}
        self.min_nodes = None
        self.max_nodes = None

        self._file_path = file_path
        self._fieldnames = [
            "initial_query_length",
            "max_intermediate_query_length",
            "node_times",
            "min_nodes",
            "max_nodes",
        ]

    def _get_run(self, request_id):
        if request_id not in self._runs:
            self._runs[request_id] = self._PipelineRunTracker()

        self._runs[request_id].min_nodes_remaining = self.min_nodes
        self._runs[request_id].max_nodes_remaining = self.max_nodes

        return self._runs[request_id]

    def set_initial_query_length(self, request_id, length):
        run = self._get_run(request_id)
        run.initial_query_length = length
        run.max_intermediate_query_length.append(length)

    def set_max_intermediate_query_length(self, request_id, length):
        run = self._get_run(request_id)
        run.max_intermediate_query_length.append(
            max(length, run.max_intermediate_query_length[-1])
        )

    def set_last_node_time(self, request_id, time):
        run = self._get_run(request_id)
        run.last_node_time = time
        run.node_times.append(time)
        run.min_nodes_remaining -= 1
        run.max_nodes_remaining -= 1

    def save(self):
        file_exists = os.path.isfile(self._file_path)
        is_empty = (not file_exists) or (os.path.getsize(self._file_path) == 0)

        with open(self._file_path, mode="a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self._fieldnames)

            if is_empty:
                writer.writeheader()

            for run in self._runs.values():
                writer.writerow(run.to_dict(self.min_nodes, self.max_nodes))

        self._runs.clear()
