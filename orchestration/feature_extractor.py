import csv


class PipelineDataCollector:
    class _PipelineRunTracker:
        def __init__(self):
            self.initial_query_length = None
            self.max_intermediate_query_length = None
            self.last_node_time = None
            self.completion_time = None
            self.node_times = []

        def to_dict(self):
            return {
                "initial_query_length": self.initial_query_length,
                "max_intermediate_query_length": self.max_intermediate_query_length,
                "node_times": self.node_times,
                "completion_time": self.completion_time,
            }

    def __init__(self, file_path="pipeline_data.csv"):
        self._runs: dict = {}
        self._file_path = file_path
        self._fieldnames = [
            "request_id",
            "initial_query_length",
            "max_intermediate_query_length",
            "node_times",
        ]

    def _get_run(self, request_id):
        if request_id not in self._runs:
            self._runs[request_id] = self._PipelineRunTracker()
        return self._runs[request_id]

    def set_initial_query_length(self, request_id, length):
        run = self._get_run(request_id)
        run.initial_query_length = length
        run.max_intermediate_query_length = length

    def set_max_intermediate_query_length(self, request_id, length):
        run = self._get_run(request_id)
        if length > run.max_intermediate_query_length:
            run.max_intermediate_query_length = length

    def set_last_node_time(self, request_id, time):
        run = self._get_run(request_id)
        run.last_node_time = time
        run.node_times.append(time)

    def save(self):
        with open(self._file_path, mode="w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self._fieldnames)
            writer.writeheader()
            for request_id, run in self._runs.items():
                data = run.to_dict()
                data["request_id"] = request_id
                writer.writerow(data)

        self._runs.clear()
