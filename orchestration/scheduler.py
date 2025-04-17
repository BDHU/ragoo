from itertools import repeat
import json
import multiprocessing
import grpc
import sys
import time
import utils
import load_balancer
from typing import Tuple
from queue import Queue
from concurrent import futures
from protos import scheduler_pb2_grpc, node_pb2_grpc, node_pb2
from collections import defaultdict
from dataclasses import dataclass
from typing import Any
from feature_extractor import PipelineDataCollector
import logging
import os
import numpy as np
import treelite.gtil
from treelite.frontend import load_xgboost_model

RESPONSE_METADATA_INDEX = 1
DEFAULT_SLO_LATENCY = 11  # seconds
ENFORCE_SLO = False
DEFAULT_PIPELINE_METRICS_WINDOW = 48

workspace_dir = os.environ["WORKSPACE_DIR"]
sys.path.append(workspace_dir)

from ragoo.utils import ResponseMetadata
from ragoo.models.transform import runs_to_np_batch
import sys

SCHEDULER_LOG_FILENAME = f"{workspace_dir}/log/scheduler.log"
os.makedirs(os.path.dirname(f"{workspace_dir}/log/"), exist_ok=True)
if os.path.exists(SCHEDULER_LOG_FILENAME):
    os.remove(SCHEDULER_LOG_FILENAME)

# Configure logging to both file and stderr
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(SCHEDULER_LOG_FILENAME, mode="w"),
        logging.StreamHandler(sys.stderr),
    ],
)


def get_response_metadata(response: Any):
    """This is called by the _handle_completed_request by the Scheduler to get each request's metadata"""
    if len(response) == 2:
        meta = response[RESPONSE_METADATA_INDEX]
        return ResponseMetadata(
            prompt_tokens=meta["prompt_tokens"],
            completion_tokens=meta["completion_tokens"],
        )
    else:
        raise ValueError(
            f"Expect the final returned value to contain output Metadata. Invalid response format: {response}"
        )


@dataclass
class SchedulerStatus:
    """
    Status of the scheduler.
    """

    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    seconds_per_token: float = 0.0
    tokens_per_second: float = 0.0
    num_finished_req: int = 0
    num_dropped_req: int = 0
    num_slo_violations: int = 0

    def __post_init__(self):
        self.total_tokens = self.total_prompt_tokens + self.total_completion_tokens
        self.num_processed_req = self.num_finished_req + self.num_dropped_req


class SchedulerFront(scheduler_pb2_grpc.SchedulerServicer):
    def __init__(self):
        logging.info("[SCH]: Initializing SchedulerFront...")
        self.modes = json.loads(sys.argv[2].replace('\\"', '"'))
        logging.info(f"[SCH]: Modes {self.modes}")
        self.request_queue = Queue()
        logging.info("[SCH] Initializing request queue...")
        self.lb = load_balancer.LoadBalancer()
        self.id_to_servers = defaultdict(list)
        self.partitions = defaultdict(list)

        self.pipeline_collector = PipelineDataCollector()
        self.id_to_time = {}
        self.node_request_times = {}

        self.num_requests = 0
        self.system_status = SchedulerStatus()

    def _init_id_metadata(self):
        self.id_to_time = {}

    def RegisterServer(self, request, context):
        node_info = json.loads(request.payload)
        node_id = node_info["node_id"]
        node_address = node_info["address"]
        rag_name = node_info["rag_name"]
        self.id_to_servers[node_id].append(node_address)
        self.lb.add_address(node_id=node_id, address=node_address)
        logging.info(
            f"[SCH]: Registered server {node_id} at {node_address} of RAG '{rag_name}'"
        )
        return node_pb2.Response(payload="")

    def RunRAG(self, request, context):
        """Initialize a request, add SLO information if necessary"""
        try:
            self.num_requests += 1
            request_id = self.num_requests
            request_info = json.loads(request.payload)
            request_info["request_id"] = request_id
            slo_latency = request_info.get("slo_latency", DEFAULT_SLO_LATENCY)
            req_deadline = time.monotonic() + slo_latency
            self.request_queue.put(request_info)
            self.id_to_time[request_id] = {
                "start_time": time.monotonic(),
                "end_time": None,
                "slo_latency": slo_latency,
                "request_deadline": req_deadline,
                "pipeline_start_time": {},
            }
        except Exception as e:
            logging.error(f"[SCH]: Error while processing request: {e}")
            exit()
        return node_pb2.Response(payload=str(request_id))

    def DumpPipelineData(self, request, context):
        self.pipeline_collector.save()
        return node_pb2.Response(payload="")

    def GetRequestMetrics(self, request, context):
        metrics = json.dumps(
            {
                "times": self.id_to_time,
            }
        )

        return node_pb2.Response(payload=metrics)

    def GetSchedulerStatus(self, request, context):
        payload = self.system_status
        return node_pb2.Response(payload=json.dumps(payload.__dict__))

    def RecvResponse(self, request, context):
        try:
            response = json.loads(request.payload)

            node_id = response["node_id"]
            request_id = response["request_id"]
            self.lb.decrement_pending(response["address"])

            duration = time.monotonic() - self.node_request_times[request_id]
            self.pipeline_collector.set_last_node_time(request_id, duration)

            logging.info(
                f"[SCH]: Received response for request {request_id} from node {node_id}"
            )

            if self.modes[node_id] == utils.MODE_TYPES[1]:
                key = (request_id, node_id)
                self.partitions[key].append(response["output"])
                if len(self.partitions[key]) == len(self.id_to_servers[node_id]):
                    response = {
                        "request_id": request_id,
                        "node_id": node_id,
                        "output": str(self.partitions[key]),  # TODO: Add joining logic
                    }
                    self.request_queue.put(response)
                    del self.partitions[key]
            else:
                self.pipeline_collector.set_max_intermediate_query_length(
                    request_id, len(response["output"])
                )
                self.request_queue.put(response)

            return node_pb2.Response(payload="")
        except Exception as e:
            logging.error(f"[SCH]: Error while receiving response: {e}")
            exit()

    def return_requests(self):
        try:
            requests = []
            while not self.request_queue.empty():
                requests.append(self.request_queue.get())
            return requests
        except Exception as e:
            logging.error(f"[SCH]: Error while returning requests: {e}")
            exit()

    def update_scheduler_status(self, status: SchedulerStatus):
        logging.info(f"[SCH]: Updating scheduler status: {status}")
        self.system_status = status


class Scheduler:
    def __init__(self):
        self.server, self.scheduler_frontend = launch_server()
        logging.info(
            f"[SCH]: Initializing scheduler at address {utils.get_ip_address()}:{utils.SCHEDULER_PORT}"
        )

        self.computation_graph = utils.load_node_config(
            sys.argv[1], logfile=SCHEDULER_LOG_FILENAME
        )
        num_servers = int(sys.argv[3])

        logging.info("[SCH] Waiting for all node servers to register...")

        while (
            sum(len(v) for v in self.scheduler_frontend.id_to_servers.values())
            < num_servers
        ):
            time.sleep(1)

        logging.info("[SCH]: All node servers have registered...")

        self.scheduler_frontend.pipeline_collector.max_nodes = 1

        self.loop_mode = len(sys.argv) > 4
        if self.loop_mode:
            self.id_to_count = defaultdict(lambda: 1)
            self.iterations = int(sys.argv[4])
            self.end_condition = (
                None
                if len(sys.argv) <= 5
                else lambda output: sys.argv[5] in str(output)
            )
            self.scheduler_frontend.pipeline_collector.max_nodes *= self.iterations

        self._init_request_metadata()
        self._init_generation_stats()
        self._init_sys_stats()
        self._init_pipeline_stats()
        self.enforce_slo = ENFORCE_SLO

        try:
            model_path = f"{workspace_dir}/ragoo/models/xgb_model.json"
            self.model = load_xgboost_model(model_path)
            self.n_threads = multiprocessing.cpu_count() // 4

            logging.info(f"[SCH]: Model loaded successfully from {model_path}.")
        except Exception as e:
            self.model = None
            logging.info(
                f"[SCH]: Error loading model: {str(e)}. Skipping loading model. Using default SLO latency."
            )

    def _init_pipeline_stats(self):
        self.pipeline_latencies = {}
        self.pipeline_metrics_window = DEFAULT_PIPELINE_METRICS_WINDOW

    def _init_request_metadata(self):
        self.id_to_pipeline_stage = {}
        self.id_to_parameters = {}

    def _init_generation_stats(self):
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_tokens = 0
        self.num_finished_req = 0
        self.num_dropped_req = 0
        self.slo_violations = 0
        self.tokens_per_second = 0
        self.seconds_per_token = 0
        self.completion_tokens_per_batch = []
        self.timestamps_per_batch = []
        self.slo_violation_penalty = 0

    def _update_generation_stats(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        finished_req: int = 0,
        dropped_req: int = 0,
        slo_violations: int = 0,
    ):
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_tokens += prompt_tokens + completion_tokens
        self.num_finished_req += finished_req
        self.num_dropped_req += dropped_req
        self.slo_violations += slo_violations

        # TODO update tokens per second and seconds per token

    def _update_violation_penalty(self, slo_violations: int = 0):
        self.slo_violation_penalty = max(0, self.slo_violation_penalty + slo_violations)

    def _init_sys_stats(self):
        self.window_prev_time = 0
        self.window_size = (
            20  # calculate tokens/second and seconds/token every 20 iterations
        )
        self.window_total_completion_tokens = 1
        self.window_initialized = False

    def update_tokens_stats(self, req_start_time, req_finish_time):
        if not self.window_initialized:
            self.window_prev_time = req_start_time
            self.window_initialized = True

        elapsed_time = req_finish_time - self.window_prev_time
        tokens_per_second = self.window_total_completion_tokens / elapsed_time
        seconds_per_token = elapsed_time / self.window_total_completion_tokens
        if self.num_finished_req % self.window_size == 0:
            self.window_prev_time = req_finish_time
            self.window_total_completion_tokens = 5
        logging.info(
            f"[SCH]: Window tokens_per_second: {tokens_per_second:.2f}, seconds_per_token: {seconds_per_token:.2f}, "
            f"elapsed_time: {elapsed_time:.2f}, window_total_completion_tokens: {self.window_total_completion_tokens}"
        )
        # Save metrics to CSV
        csv_path = f"{workspace_dir}/log/token_metrics.csv"
        write_header = not os.path.exists(csv_path)

        with open(csv_path, "a") as f:
            if write_header:
                f.write("timestamp,tokens_per_second,seconds_per_token\n")

            timestamp = time.time()
            f.write(f"{timestamp},{tokens_per_second:.6f},{seconds_per_token:.6f}\n")

        return tokens_per_second, seconds_per_token

    def _initialize_request(self, request):
        request_id = request["request_id"]
        if request_id not in self.id_to_pipeline_stage:
            self.id_to_pipeline_stage[request_id] = -1
            self.id_to_parameters[request_id] = request["parameters"]
            self.scheduler_frontend.pipeline_collector.set_initial_query_length(
                request_id, len(request["query"])
            )
            if not self.scheduler_frontend.pipeline_collector.min_nodes:
                min_nodes = len(request["parameters"])
                self.scheduler_frontend.pipeline_collector.min_nodes = min_nodes
                self.scheduler_frontend.pipeline_collector.max_nodes *= min_nodes

        return request_id

    def _process_pipeline_stage(
        self,
        request,
        request_id,
        pipeline_stage,
        req_estimated_time_left,
    ):
        prev_output = (
            request["query"]
            if pipeline_stage == 0
            and (
                not self.loop_mode
                or (self.loop_mode and self.id_to_count[request_id] == 1)
            )
            else request["output"]
        )
        self.process(
            request_id,
            prev=prev_output,
            parameters=self.id_to_parameters[request_id][pipeline_stage],
            operation=self.computation_graph[pipeline_stage],
            req_estimated_time_left=req_estimated_time_left,
        )

    def _handle_completed_request(self, request, request_id):
        output = request["output"]
        if (
            self.loop_mode
            and self.id_to_count[request_id] < self.iterations
            and (not self.end_condition or not self.end_condition(output))
        ):
            self.id_to_count[request_id] += 1
            self.id_to_pipeline_stage[request_id] = -1
            self.update_all_pipeline_stats(request, loop_end_time=time.monotonic())
            self.scheduler_frontend.request_queue.put(request)
        else:
            end_time = time.monotonic()
            self.scheduler_frontend.id_to_time[request_id]["end_time"] = end_time
            request_slo_deadline = self.scheduler_frontend.id_to_time[request_id][
                "request_deadline"
            ]
            if end_time > request_slo_deadline:
                self._update_generation_stats(slo_violations=1)
                self._update_violation_penalty(slo_violations=1)
            else:
                self._update_generation_stats(finished_req=1)
                self._update_violation_penalty(slo_violations=-1)
                
            self.update_all_pipeline_stats(request)
            response_meta = get_response_metadata(output)
            self._update_generation_stats(
                prompt_tokens=response_meta.prompt_tokens,
                completion_tokens=response_meta.completion_tokens,
                finished_req=1,
            )
            self.window_total_completion_tokens += response_meta.completion_tokens
            self.num_finished_req += 1
            try:
                self.tokens_per_sec, self.seconds_per_tok = self.update_tokens_stats(
                    req_start_time=self.scheduler_frontend.id_to_time[request_id][
                        "start_time"
                    ],
                    req_finish_time=end_time,
                )
            except ZeroDivisionError:
                logging.error(
                    f"[SCH]: Division by zero error while calculating tokens per second. Skipping update."
                )
            self.scheduler_frontend.update_scheduler_status(
                SchedulerStatus(
                    total_prompt_tokens=self.total_prompt_tokens,
                    total_completion_tokens=self.total_completion_tokens,
                    seconds_per_token=self.seconds_per_tok,
                    tokens_per_second=self.tokens_per_sec,
                    num_finished_req=self.num_finished_req,
                    num_dropped_req=self.num_dropped_req,
                    num_slo_violations=self.slo_violations,
                )
            )
            total_time = (
                end_time - self.scheduler_frontend.id_to_time[request_id]["start_time"]
            )
            self.cleanup_request_data(request)

    def slo_ok(self, request_info):
        return self.slo_violation_penalty <= 0

    def cleanup_request_data(self, request_info):
        """This function is called last during completed request handling"""
        req_id = request_info["request_id"]
        self.id_to_pipeline_stage.pop(req_id, None)
        self.id_to_parameters.pop(req_id, None)
        self.scheduler_frontend.node_request_times.pop(req_id, None)
        if self.loop_mode:
            self.id_to_count.pop(req_id, None)

    def drop_request(self, request_info):
        # TODO need to update this function
        try:
            req_id = request_info["request_id"]
            self._update_generation_stats(dropped_req=1)
            self.scheduler_frontend.update_scheduler_status(
                SchedulerStatus(
                    total_prompt_tokens=self.total_prompt_tokens,
                    total_completion_tokens=self.total_completion_tokens,
                    seconds_per_token=self.seconds_per_tok,
                    tokens_per_second=self.tokens_per_sec,
                    num_finished_req=self.num_finished_req,
                    num_dropped_req=self.num_dropped_req,
                    num_slo_violations=self.slo_violations,
                )
            )
            self.cleanup_request_data(request_info)
            # only drop requests that haven't been processed yet
            # logging.info(f"[SCH]: Dropped new request {req_id} due to SLO violation.")
        except Exception as e:
            logging.error(f"[SCH]: Error while dropping request: {e}")

    def calculate_avg_latency_from_stage(self, start_pipeline_stage: int) -> float:
        """
        Calculates the estimated total average latency from a given pipeline stage
        to the end of the pipeline.

        Args:
            start_pipeline_stage: The pipeline stage index to start calculation from.

        Returns:
            The sum of average latencies for each stage from start_pipeline_stage onwards.
        """
        total_avg_latency = 0.0
        max_stage = len(self.computation_graph) - 1
        if not start_pipeline_stage:
            return 0.0
        if start_pipeline_stage < 0:
            return 0.0
        if start_pipeline_stage not in self.pipeline_latencies:
            return 0.0
        if len(self.pipeline_latencies.get(start_pipeline_stage)) <= 0:
            return 0.0
        return sum(self.pipeline_latencies.get(start_pipeline_stage)) / len(
            self.pipeline_latencies.get(start_pipeline_stage)
        )

    def batched_estimate_time_left(self, requests: list):
        start_time = time.monotonic()
        runs = [
            self.scheduler_frontend.pipeline_collector._get_run(
                self._initialize_request(r)
            )
            for r in requests
        ]

        arr = runs_to_np_batch(runs).astype(np.float32)
        pred_np = treelite.gtil.predict(self.model, data=arr, nthread=self.n_threads, pred_margin=False)
        flat_preds = pred_np[:, 0, 0].tolist()
        elapsed = time.monotonic() - start_time
        logging.info(f"[SCH]: Estimated times: {flat_preds}. Done in {elapsed:.4f}s.")
        return flat_preds

    def estimate_time_left(self, request):
        req_id = request["request_id"]
        try:
            start_time = time.monotonic()

            req_start_time = self.scheduler_frontend.id_to_time[req_id]["start_time"]
            elapsed_time = time.monotonic() - req_start_time

            # get the current pipeline stage, BEFORE execution
            req_ddl = self.scheduler_frontend.id_to_time[req_id]["request_deadline"]
            pipeline_stage = self.id_to_pipeline_stage[req_id]
            # get the average time it takes to process from the beginning
            # of the current stage till completion
            avg_stage_till_completion = self.calculate_avg_latency_from_stage(
                start_pipeline_stage=pipeline_stage
            )
            estimated_completion_time = (
                req_start_time + elapsed_time + avg_stage_till_completion
            )
            estimated_time_left = req_ddl - estimated_completion_time
            end_time = time.monotonic()
            logging.info(
                f"[SCH]: Estimated time left for request {req_id}: {estimated_time_left:.3f} seconds. Estimate was made in {end_time - start_time} seconds."
            )
            return estimated_time_left
        except Exception as e:
            logging.error(f"[SCH]: Error while estimating request time: {e}")

    def update_all_pipeline_stats(self, request, loop_end_time=None):
        try:
            for pipeline_stage in range(len(self.computation_graph)):
                self.update_pipeline_stats(
                    request, pipeline_stage, loop_end_time=loop_end_time
                )
        except Exception as e:
            logging.error(f"[SCH]: Error while updating all pipeline stats: {e}")

    def update_pipeline_stats(self, request, pipeline_stage, loop_end_time=None):
        try:
            request_id = request["request_id"]
            request_end_time = self.scheduler_frontend.id_to_time.get(request_id).get(
                "end_time", None
            )
            if request_end_time is None:
                if loop_end_time is not None:
                    request_end_time = loop_end_time

            if request_end_time is None:
                return
            # This is pipeline stage that was just processed
            if pipeline_stage < 0:
                return
            request_pipeline_start_time = (
                self.scheduler_frontend.id_to_time.get(request_id)
                .get("pipeline_start_time")
                .get(pipeline_stage)
            )
            if request_pipeline_start_time is None:
                return
            request_latency = request_end_time - request_pipeline_start_time

            if pipeline_stage not in self.pipeline_latencies:
                self.pipeline_latencies[pipeline_stage] = []

            self.pipeline_latencies.get(pipeline_stage).append(request_latency)
            if (
                len(self.pipeline_latencies.get(pipeline_stage))
                > self.pipeline_metrics_window
            ):
                self.pipeline_latencies.get(pipeline_stage).pop(0)
            logging.info(
                f"[SCH]: Updated pipeline stats for stage {pipeline_stage} for request {request_id}"
            )
            logging.info(
                f"[SCH]: Pipeline stage {pipeline_stage} latencies: {self.pipeline_latencies.get(pipeline_stage)}"
            )
        except Exception as e:
            logging.error(f"[SCH]: Error while updating pipeline stats: {e}")

    def _is_new_request(self, request):
        try:
            req_id = request["request_id"]
            pipeline_stage = self.id_to_pipeline_stage.get(req_id, None)
            if pipeline_stage is None:
                return True
            if pipeline_stage <= 0 and not self.loop_mode:
                return True
            if pipeline_stage <= 0 and self.loop_mode and self.id_to_count[req_id] == 1:
                return True
            return False
        except Exception as e:
            logging.error(f"[SCH]: Error while checking if request is new: {e}")

    def run(self, use_model=False):
        logging.info(f"[SCH]: Using model={use_model}")
        csv_path = f"{workspace_dir}/log/request_processing_times.csv"
        write_header = not os.path.exists(csv_path)
        with open(csv_path, 'a') as f:
            while True:
                requests = self.scheduler_frontend.return_requests()
                if not requests:
                    continue

                if use_model and self.model:
                    time_predictions = self.batched_estimate_time_left(requests)
                else:
                    time_predictions = repeat(None)

                for request, req_estimated_time_left in zip(requests, time_predictions):
                    req_start = time.monotonic()
                    request_id = self._initialize_request(request)
                    self.id_to_pipeline_stage[request_id] += 1
                    pipeline_stage = self.id_to_pipeline_stage[request_id]

                    # update pipeline_start_time in id_to_time
                    pipeline_start_time = time.monotonic()
                    request_pipeline_start_time = self.scheduler_frontend.id_to_time[
                        request_id
                    ]["pipeline_start_time"]
                    request_pipeline_start_time[pipeline_stage] = pipeline_start_time

                    if self.enforce_slo:
                        if not self.slo_ok(request):
                            # logging.info(
                            #     f"[SCH]: SLO violation detected for with penalty {self.slo_violation_penalty}"
                            # )
                            if self._is_new_request(request):
                                self.drop_request(
                                    request
                                )  # drop only requests which aren't processed yet.
                                # req_estimated_time_left = self.estimate_time_left(request)
                                # pass    #T TODO fow not don't do anything
                                # Log and save request processing time to CSV
                                req_end = time.monotonic()
                                processing_time = req_end - req_start
                                
                                # Save to CSV file
                                csv_path = f"{workspace_dir}/log/request_processing_times.csv"
                                write_header = not os.path.exists(csv_path)
                                
                                # with open(csv_path, 'a') as f:
                                if write_header:
                                    f.write("timestamp,request_id,processing_time\n")
                                timestamp = time.time()
                                f.write(f"{timestamp},{request_id},{processing_time:.6f}\n")
                                continue

                    # get already elapsed time
                    # estimate time till completion
                    if not req_estimated_time_left or not use_model:
                        req_estimated_time_left = self.estimate_time_left(request)

                    try:
                        if pipeline_stage >= len(self.computation_graph):
                            self._handle_completed_request(request, request_id)
                        else:
                            # TODO: tentative plan: instead of calling process() immediately, for each component
                            # in one stage, we define the batch size and allocate a bin for each component,
                            # whenever, a bin is filled, the process is triggered!
                            # last, if all requests are exaughsted, we submit all request from all bins that haven't reached
                            # their max batch sizes. (alternatively, we can use a timeout?)
                            self._process_pipeline_stage(
                                request,
                                request_id,
                                pipeline_stage,
                                req_estimated_time_left,
                            )
                        req_end = time.monotonic()
                        processing_time = req_end - req_start
                        logging.info(
                            f"[SCH]: Request {request_id} took {processing_time:.4f} seconds to process"
                        )
                        
                        # Save to CSV file
                        csv_path = f"{workspace_dir}/log/request_processing_times.csv"
                        write_header = not os.path.exists(csv_path)
                        
                        # with open(csv_path, 'a') as f:
                        if write_header:
                            f.write("timestamp,request_id,processing_time\n")
                        timestamp = time.time()
                        f.write(f"{timestamp},{request_id},{processing_time:.6f}\n")
                    except Exception as e:
                        logging.error(f"[SCH]: Error while processing request: {e}")
                        exit()

    def _format_request(
        self,
        request_id,
        prev,
        parameters,
        operation,
        req_estimated_time_left,
    ):
        return json.dumps(
            {
                "request_id": request_id,
                "req_estimated_time_left": req_estimated_time_left,
                "func_module": operation.get("func_module"),
                "func_name": operation.get("func_name"),
                "args": (
                    ([prev] + parameters["args"])
                    if prev is not None
                    else parameters["args"]
                ),
                "kwargs": parameters["kwargs"],
            }
        )

    def _get_addresses(self, node_id) -> list:
        servers = self.scheduler_frontend.id_to_servers.get(node_id, [])
        mode = self.scheduler_frontend.modes[node_id]
        if mode == utils.MODE_TYPES[0]:
            return [self.scheduler_frontend.lb.get_best_address(node_id)]
        elif mode == utils.MODE_TYPES[1]:
            return servers
        raise ValueError(
            f"Invalid mode '{mode}' for node {node_id}. Expected 'replication' or 'partition'."
        )

    def process(
        self,
        request_id,
        prev,
        parameters,
        operation,
        req_estimated_time_left,
    ):
        addresses = self._get_addresses(str(operation["calling_obj_id"]))
        # logging.info(
        #     f"[SCH]: Processing stage {self.id_to_pipeline_stage[request_id]} for request {request_id} on addresses {addresses}",
        # )
        for address in addresses:
            stub = self.scheduler_frontend.lb.address_to_stub.get(address)
            # with grpc.insecure_channel(address) as channel:
            #     stub = node_pb2_grpc.NodeStub(channel)
            request_payload = self._format_request(
                request_id, prev, parameters, operation, req_estimated_time_left
            )
            self.scheduler_frontend.node_request_times[request_id] = (
                time.monotonic()
            )
            stub.RecvRequest(node_pb2.Request(payload=request_payload))
            logging.info(
                f"[SCH]: Sent request to {address} with for request_id {request_id}",
            )


def launch_server() -> Tuple[grpc.Server, SchedulerFront]:
    scheduler_server = SchedulerFront()
    server = start_server(scheduler_server)
    return server, scheduler_server


def start_server(scheduler_server):
    logging.info("[SCH] Starting gRPC server...")
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    scheduler_pb2_grpc.add_SchedulerServicer_to_server(scheduler_server, server)
    server.add_insecure_port(f"[::]:{utils.SCHEDULER_PORT}")
    logging.info("[SCH] Adding insecure port to server...")
    server.start()
    return server


if __name__ == "__main__":
    scheduler = Scheduler()
    scheduler.run()
