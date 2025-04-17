import json
import time
import grpc
import heapq
import sys
import os
import importlib
import inspect
import utils
from collections import OrderedDict
from typing import Tuple
from concurrent import futures
from queue import Queue
from protos import node_pb2, node_pb2_grpc, scheduler_pb2_grpc, scheduler_pb2
from vllm import RequestOutput
import signal

project_root = os.environ["WORKSPACE_DIR"]
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import logging


from ragoo.rag.retrieve import ChromaRetriever
from ragoo.core.graph import CallNode
from ragoo.rag.langchain.llms.chat_models import LangchainChatOpenAI

output_dir = os.environ["WORKSPACE_DIR"]
NODE_ID = os.environ["NODE_ID"]
NODE_LOG_FILENAME = f"{output_dir}/log/node{NODE_ID}.log"
os.makedirs(os.path.dirname(f"{output_dir}/log/"), exist_ok=True)
if os.path.exists(NODE_LOG_FILENAME):
    os.remove(NODE_LOG_FILENAME)
logging.basicConfig(
    filename=NODE_LOG_FILENAME,
    level=logging.INFO,
    filemode="a",
)

ENFORCE_SLO = True


class BatchedRequests:
    """
    BatchedRequests is a simple container to hold the batched request information.
    It will be used to process the requests in a batch manner.
    """

    def __init__(
        self,
        func_name: str,
        func_module: str,
        batched_ids: list,
        batched_args: list,
        batched_kwargs: dict,
    ):
        self.func_name = func_name
        self.func_module = func_module
        self.batched_ids = batched_ids
        self.batched_args = batched_args
        self.batched_kwargs = batched_kwargs


class RequestsQueue:
    def __init__(
        self,
        enforce_slo: bool = ENFORCE_SLO,
    ):
        self.enforce_slo = enforce_slo
        if enforce_slo:
            self.queue = []
        else:
            self.queue = Queue()

    def put(self, request):
        try:
            if self.enforce_slo:
                req_estimated_time_left = json.loads(request).get(
                    "estimated_time_left", 0
                )
                heapq.heappush(self.queue, (req_estimated_time_left, request))
            else:
                self.queue.put(request)
        except Exception as e:
            logging.exception(f"Failed to put request in queue: {e}")

    def get(self):
        try:
            if self.enforce_slo:
                return heapq.heappop(self.queue)[1]
            else:
                return self.queue.get()
        except Exception as e:
            logging.exception(f"Failed to get request from queue: {e}")

    def empty(self):
        if self.enforce_slo:
            return len(self.queue) <= 0
        else:
            return self.queue.empty()


class NodeFront(node_pb2_grpc.NodeServicer):
    def __init__(self):
        self.request_queue = RequestsQueue()

    def RecvRequest(self, request, context):
        self.request_queue.put(request.payload)
        return node_pb2.Response(payload="")

    def return_requests(
        self,
        batch_size: int,
        max_delay: float,
        disable_delay: bool = False,  # disable delay for testing
        enforce_batch_size: bool = False,  # enforce batch size for testing, will disable delay
    ):
        """This function will return a batch for Node to process.
        It will either deque the number of requests based on the configured batch size,
        or return all the requests in the queue if the queue size is less than the batch.
        Or just simply return when the max_delay is exceeded.
        If the queue is empty, just wait until it's not.

        Return:
        This function will return a list of batch of requests, each item in the list represents a batch of requests belonging to a single function.
        There can be multiple functions, lying inside requests_q
        """

        def read_requests():
            """
            Helper function to read requests from the queue until max_delay is reached.
            """
            requests_q = (
                OrderedDict()
            )  # Use OrderedDict to maintain requests queue for each function of a RAG component
            num_requests = 0
            start = time.monotonic()
            while True:
                while not self.request_queue.empty():
                    req = self.request_queue.get()
                    num_requests += 1
                    req = json.loads(req)  # Decode the JSON payload to a dict
                    try:
                        func_name = req.get("func_name", None)
                    except KeyError:
                        raise ValueError(
                            f"Received a request without a 'func_name'. This should not happen. Payload: {req}"
                        )

                    if func_name not in requests_q:
                        requests_q[func_name] = []
                    requests_q[func_name].append(req)
                    if (
                        requests_q[func_name]
                        and len(requests_q[func_name]) >= batch_size
                    ):
                        results = requests_q[
                            func_name
                        ]  # Return the requests for the specific function when we reach batch size
                        # put everything back into request_queue
                        for k, v in requests_q.items():
                            if (
                                k != func_name
                            ):  # skip the current function's because it will be processed in the batch
                                for item in v:
                                    self.request_queue.put(json.dumps(item))
                        end = time.monotonic()
                        logging.info(
                            f"[NODE]: Queue Processed {num_requests} requests in {(end - start):.4f} seconds."
                        )
                        return [results]

                if enforce_batch_size:
                    assert (
                        disable_delay is True
                    ), "Enforcing batch size should disable delay"
                    # If we are enforcing batch size, we will wait until the queue is empty
                    continue

                # If the queue is empty, wait for a bit before checking again
                if not disable_delay:
                    if time.monotonic() - start >= max_delay:
                        if len(requests_q) <= 0:
                            return None
                        else:
                            logging.info(
                                f"[NODE]: Queue become empty. Processed {num_requests} requests in {(time.monotonic() - start):.4f} seconds."
                            )
                            leftover_requests = []
                            for _, v in requests_q.items():
                                if (
                                    len(v) > 0
                                ):  # Return the remaining requests in the queue as a batch
                                    leftover_requests.append(v)
                            return leftover_requests
                else:
                    if len(requests_q) > 0:
                        leftover_requests = []
                        for _, v in requests_q.items():
                            if len(v) > 0:
                                leftover_requests.append(v)
                        return leftover_requests

        requests = read_requests()
        if requests is None:
            return None

        def make_batch(available_requests):
            """Make a batch of requests from the queue."""
            batch_size = len(available_requests)

            batch_func_module = available_requests[0].get(
                "func_module", None
            )  # Get the module from the first request
            batch_func_name = available_requests[0].get(
                "func_name", None
            )  # Get the function name from the first request

            num_args = len(
                available_requests[0].get("args", None)
            )  # Get the args from the first request to determine the structure
            batched_args = [
                [] for _ in range(num_args)
            ]  # Prepare a list of lists for each argument position
            batched_kwargs = {
                key: [] for key in available_requests[0].get("kwargs", {}).keys()
            }  # Prepare a dict of lists for each kwargs key

            batched_ids = []
            for request in available_requests:
                try:
                    # Decode the payload
                    func_module = request["func_module"]
                    if func_module != batch_func_module:
                        logging.warning(
                            f"Skipping request with different module {func_module} in the batch due to mismatch with {batch_func_module}."
                        )
                        continue
                    func_name = request["func_name"]
                    if func_name != batch_func_name:
                        logging.warning(
                            f"Skipping request with different function {func_name} in the batch due to mismatch with {batch_func_name}."
                        )
                        continue
                    args = request.get("args", [])
                    for i, args in enumerate(args):
                        if i < len(batched_args):
                            batched_args[i].append(args)
                        else:
                            raise ValueError(
                                f"Index {i} found in args of request but not in the first request's args structure."
                            )

                    kwargs = request.get("kwargs", {})
                    for k, v in kwargs.items():
                        if k in batched_kwargs:
                            batched_kwargs[k].append(v)
                        else:
                            raise ValueError(
                                f"Key '{k}' found in kwargs of request but not in the first request's kwargs structure."
                            )

                    request_id = request["request_id"]
                    batched_ids.append(request_id)  # Collect request IDs for tracking
                except json.JSONDecodeError as e:
                    logging.error(
                        f"Failed to decode request payload: {request}. Error: {e}"
                    )
            logging.info(
                f"[NODE]: Created batch with {len(batched_ids)} requests for function '{batch_func_name}' from module '{batch_func_module}'."
            )
            return BatchedRequests(
                func_name=batch_func_name,
                func_module=batch_func_module,
                batched_ids=batched_ids,
                batched_args=batched_args,
                batched_kwargs=batched_kwargs,
            )

        return [make_batch(r) for r in requests]


class Node:
    """sys argv:

    - sys.argv[0]: The parameters to init a RAG component
    - sys.argv[1]: The address of the scheduler (host:port)
    - sys.argv[2]: The Scheduler address
    - sys.argv[3]: The batch size
    - sys.argv[4]: The max delay
    - sys.argv[5]: vllm port
    """

    def __init__(self):
        logging.info(f"[NODE]: Initializing node...")
        self.scheduler_address = f"{sys.argv[2]}:{utils.SCHEDULER_PORT}"
        logging.info(f"[NODE]: batch size is: {sys.argv[3]}")
        self.batch_size = int(sys.argv[3].strip())
        logging.info(f"[NODE]: max delay is: {sys.argv[4]}")
        self.max_delay = float(sys.argv[4].strip())
        logging.info(f"[NODE]: vllm port is: {sys.argv[5]}")
        vllm_port = sys.argv[5]
        self.vllm_port = int(vllm_port.strip())

        self.server, self.node_frontend, self.server_address = launch_server()
        self.initialize_component()
        self.register_server()

    def initialize_component(self):
        try:
            parameters = utils.load_node_config(sys.argv[1])
        except:
            logging.exception(
                f"[NODE {self.server_address}]: Failed to load parameters from config file: {sys.argv[1]}"
            )
        try:
            module = importlib.import_module(parameters["calling_class_import_module"])
        except:
            logging.exception(
                f"[NODE {self.server_address}]: Failed to load module {parameters['calling_class_import_module']}"
            )
        try:
            RAGComponent = getattr(module, parameters["calling_class"])
        except:
            logging.exception(
                f"[NODE {self.server_address}]: Failed to load component {parameters['calling_class']}"
            )
        logging.info(
            f"[NODE {self.server_address}]: Initializing component {RAGComponent}"
        )
        try:
            logging.info(
                f"[NODE {self.server_address}]: original RAG component: {RAGComponent} has type: {type(RAGComponent)}"
            )
            if issubclass(RAGComponent, LangchainChatOpenAI):
                logging.info(
                    f"[NODE {self.server_address}]: Change ports here to {self.vllm_port}"
                )
                logging.info(
                    f"[NODE {self.server_address}]: kwargs: {parameters['calling_class_init_params']}"
                )
                parameters["calling_class_init_params"]["kwargs"][
                    "openai_port"
                ] = self.vllm_port

            self.rag_component = RAGComponent(
                *parameters["calling_class_init_params"].pop("args", ()),
                **parameters["calling_class_init_params"].pop("kwargs", {}),
                **parameters["calling_class_init_params"],
            )
        except:
            logging.exception(
                f"[NODE {self.server_address}]: Failed to initialize component {RAGComponent}"
            )
        logging.info(
            f"[NODE {self.server_address}]: Initialized component {self.rag_component}"
        )
        self.node_id = str(parameters["calling_obj_id"])
        self.rag_name = parameters["calling_class"]

    def register_server(self):
        self.channel = grpc.insecure_channel(self.scheduler_address)
        self.stub = scheduler_pb2_grpc.SchedulerStub(self.channel)
        # with grpc.insecure_channel(self.scheduler_address) as channel:
        #     stub = scheduler_pb2_grpc.SchedulerStub(channel)
        try:
            self.stub.RegisterServer(
                scheduler_pb2.Request(
                    payload=json.dumps(
                        {
                            "node_id": self.node_id,
                            "address": self.server_address,
                            "rag_name": self.rag_name,
                        }
                    )
                )
            )
            logging.info(
                f"[NODE {self.server_address}] ({self.rag_component}): Registered with scheduler"
            )
        except grpc.RpcError as e:
            logging.error(
                f"[NODE {self.server_address}] ({self.rag_component}): Failed to register with scheduler: {e}"
            )

    def run(self):
        try:
            while True:
                batched_requests = self.node_frontend.return_requests(
                    batch_size=self.batch_size,
                    max_delay=self.max_delay,
                    disable_delay=False,
                    enforce_batch_size=False,
                )  # TODO adjust

                if not batched_requests:
                    # Sleep for a short duration to avoid busy waiting
                    continue
                for batch in batched_requests:
                    self.batched_process(batch)
                # for request in requests:
                #     self.process(json.loads(request))
        except Exception as e:
            logging.exception(e)

    def batched_process(self, batched_requests):
        module = importlib.import_module(batched_requests.func_module)
        func_name = batched_requests.func_name
        func = getattr(module, func_name, None) or getattr(
            self.rag_component, func_name, None
        )
        args = batched_requests.batched_args
        kwargs = batched_requests.batched_kwargs
        logging.info(
            f"[NODE {self.server_address} ({self.rag_component})]: Processing batched request for function '{func_name}' with {len(batched_requests.batched_ids)} requests."
        )

        # TODO: for now, just extract a single kwargs
        kwargs = {k: v[0] for k, v in kwargs.items()}

        start = time.monotonic()
        try:
            # Set a timeout for function execution
            
            def timeout_handler(signum, frame):
                raise TimeoutError(f"Function '{func_name}' execution timed out")
            
            # Set timeout to 30 seconds (adjust as needed)
            timeout_seconds = 15
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout_seconds)
            
            try:
                if inspect.ismethod(func):
                    response = func(*args, **kwargs)
                else:
                    response = func(self.rag_component, *args, **kwargs)
                # Cancel the alarm if function completes before timeout
                signal.alarm(0)
            except TimeoutError as te:
                logging.error(f"[NODE {self.server_address}]: {str(te)}")
                response = [f"Error: Function execution timed out after {timeout_seconds} seconds"] * len(batched_requests.batched_ids)
                signal.alarm(0)
        except Exception as e:
            logging.exception(
                f"[NODE {self.server_address} ({self.rag_component})]: Failed to process batched request: {e}"
            )
        logging.info(
            f"[NODE {self.server_address} ({self.rag_component})]: Finished processing batched request for function '{func_name}'."
        )

        if isinstance(response, CallNode):
            response = response.get()
        end = time.monotonic()

        batch_latency = end - start

        # if isinstance(response, list) and isinstance(
        #     response[0], RequestOutput
        # ):  # Does not work for batched requests
        #     response = response[0].outputs[0].text

        def unpack_batch(batched_outputs):
            if not isinstance(batched_outputs, list):
                raise ValueError(
                    f"Expected a list for batched outputs, got {type(batched_outputs)}"
                )
            unpacked_response = [
                json.dumps(
                    {
                        "request_id": batched_requests.batched_ids[
                            i
                        ],  # Map back to the original request ID
                        "node_id": self.node_id,  # Include node_id for tracking
                        "output": output,
                        "address": self.server_address,
                        "proc_latency": batch_latency,
                    }
                )
                for i, output in enumerate(batched_outputs)
            ]

            logging.info(
                f"[NODE {self.server_address} ({self.rag_component})]: Finished Unpacking {len(unpacked_response)} responses from the batch."
            )
            return unpacked_response

        # with grpc.insecure_channel(self.scheduler_address) as channel:
        #     stub = scheduler_pb2_grpc.SchedulerStub(channel)
        unpacked_outputs = unpack_batch(response)
        for i, response_payload in enumerate(unpacked_outputs):
            try:
                self.stub.RecvResponse(scheduler_pb2.Request(payload=response_payload))
            except Exception as e:
                logging.exception(
                    f"[NODE {self.server_address} ({self.rag_component})]: Failed to send response for request ID: {i}. Error: {e}"
                )
        logging.info(
            f"[NODE {self.server_address} ({self.rag_component})]: Finished sending all unpacked results."
        )

    def process(self, request):
        start = time.monotonic()
        module = importlib.import_module(request["func_module"])
        func_name = request["func_name"]
        func = getattr(module, func_name, None) or getattr(
            self.rag_component, func_name, None
        )
        args = request.get("args", ())
        kwargs = request.get("kwargs", {})

        if (
            isinstance(self.rag_component, ChromaRetriever)
            and func_name == "query"
            and "query_texts" not in kwargs
            and (
                (
                    isinstance(args[0], str)
                    or (
                        isinstance(args[0], list)
                        and all(isinstance(x, str) for x in args[0])
                    )
                )
            )
        ):
            kwargs["query_texts"] = args.pop(0)

        try:
            if inspect.ismethod(func):
                response = func(*args, **kwargs)
            else:
                response = func(self.rag_component, *args, **kwargs)
        except Exception as e:
            logging.exception(
                f"[NODE {self.server_address} ({self.rag_component})]: Failed to process request: {e}"
            )

        if isinstance(response, CallNode):
            response = response.get()

        if isinstance(response, list) and isinstance(
            response[0], RequestOutput
        ):  # Does not work for batched requests
            response = response[0].outputs[0].text

        response_payload = json.dumps(
            {
                "request_id": request["request_id"],
                "node_id": self.node_id,
                "output": response,
                "address": self.server_address,
            }
        )

        with grpc.insecure_channel(self.scheduler_address) as channel:
            stub = scheduler_pb2_grpc.SchedulerStub(channel)
            stub.RecvResponse(scheduler_pb2.Request(payload=response_payload))

        end = time.monotonic()
        logging.info(
            f"[NODE {self.server_address} ({self.rag_component})]: Process finished in {(end - start):.4f} seconds."
        )


def launch_server() -> Tuple[grpc.Server, NodeFront, str]:
    try:
        node_server = NodeFront()
        server, server_port = start_server(node_server)
    except Exception as e:
        logging.exception(f"[NODE]: Failed to start server: {e}")
        exit()
    server_address = f"{utils.get_ip_address()}:{server_port}"
    logging.info(f"[NODE {server_address}]: Server started.")
    return server, node_server, server_address


def start_server(node_server):
    try:
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
        node_pb2_grpc.add_NodeServicer_to_server(node_server, server)
        port = server.add_insecure_port("[::]:0")
        server.start()
    except Exception as e:
        logging.exception(f"[NODE]: Failed to start server: {e}")
        exit()
    return server, port


if __name__ == "__main__":
    node = Node()
    node.run()
