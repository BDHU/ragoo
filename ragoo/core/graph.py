import os, inspect
from typing import Optional, List, Any, Tuple, Callable, Dict
import warnings
import pprint

LAZY_MODE = True
NODE_COUNTER = 0


def is_bound_method(func):
    return hasattr(func, "__self__") and func.__self__ is not None


class Op:
    """Operator definition."""

    def __call__(self, *args, **kwargs):
        raise NotImplementedError("Op.__call__() should be implemented by subclasses.")

    def execute(self, *args, **kwargs):
        """Perform computation of the operator."""
        raise NotImplementedError("Op.execute() should be implemented by subclasses.")


class CallOp(Op):
    """Callable-related operator."""

    def __call__(self, call, *args, **kwargs):
        return CallNode.make_from_op(self, call, args, kwargs)


class GenericOp(Op):
    """General-purpose operator"""

    def __call__(self, *args, **kwargs):
        return GenericNode.make_from_op(self, args, kwargs)


class Node:
    """A node in the computational graph."""

    # trace of computational graph
    op: Optional[Op]
    inputs: List[Any]

    # caching for dynamic computation
    cached_data: Optional[Any]
    lazy_mode: bool

    def _init(
        self,
        op: Optional[Op],
        inputs: List[Any],
        kw_inputs: Dict[str, Any],
        *args,
        num_outputs: int = 1,
        cached_data: List[object] = None,
        lazy_mode: Optional[bool] = LAZY_MODE,
        **kwargs,
    ):
        global NODE_COUNTER
        NODE_COUNTER += 1

        self.node_id = NODE_COUNTER
        self.op = op
        self.inputs = inputs
        self.kw_inputs = kw_inputs
        self.num_outputs = num_outputs
        self.cached_data = cached_data
        self.args = args
        self.kwargs = kwargs
        self.lazy_mode = lazy_mode

    def __del__(self):
        global NODE_COUNTER
        NODE_COUNTER -= 1

    def get(self):
        """Perform the task to materialize the cache."""
        if self.cached_data is not None:
            return self.cached_data
        self.cached_data = self.op.execute(
            *[i.get() if isinstance(i, Node) else i for i in self.inputs],
            **{
                k: v.get() if isinstance(v, Node) else v
                for k, v in self.kw_inputs.items()
            },
        )
        if isinstance(self.cached_data, Node):
            warnings.warn("Nested graph op {} detected!".format(self.cached_data.op))
            self.cached_data = self.cached_data.get()
        return self.cached_data

    def is_leaf(self):
        # TODO: might need to change the name, depends on whether we
        # have a DAG or not.
        return self.op is None

    def parents(self):
        parent_nodes = []
        for i in self.inputs:
            if isinstance(i, Node):
                parent_nodes.append(i)
        for i in self.kw_inputs.values():
            if isinstance(i, Node):
                parent_nodes.append(i)
        return parent_nodes

    def info(self):
        parent_nodes_id = [i.node_id for i in self.parents()]
        node_info = {
            "id": self.node_id,
            "parents": parent_nodes_id,
            "inputs": self.inputs,
            "kw_inputs": self.kw_inputs,
            "num_outputs": self.num_outputs,
            "cached_data": self.cached_data,
        }
        return node_info

    @classmethod
    def make_const(cls, data, *, lazy_mode=LAZY_MODE) -> "Node":
        node = cls.__new__(cls)
        node._init(
            op=None,
            inputs=[],
            kw_inputs={},
            cached_data=data if not isinstance(data, Node) else data.get(),
            lazy_mode=lazy_mode,
        )
        return node

    @classmethod
    def make_from_op(
        cls, op: Op, inputs: List[Any], kw_inputs: Dict[str, Any]
    ) -> "Node":
        node = cls.__new__(cls)
        node._init(op, inputs, kw_inputs)

        if not node.lazy_mode:
            node.get()
        return node

    def __repr__(self):
        return self.get().__repr__()


class GenericNode(Node):
    """General-purpose class.

    operation defined by custom op
    """

    def __init__(
        self,
        data: Any,
        *args,
        lazy_mode=LAZY_MODE,
        **kwargs,
    ):
        if isinstance(data, Node):
            cached_data = data.get()
        else:
            cached_data = data

        self._init(
            None,
            [],
            {},
            *args,
            cached_data=cached_data,
            lazy_mode=lazy_mode,
            **kwargs,
        )

    @staticmethod
    def make_from_op(
        op: Op, inputs: List[Any], kw_inputs: Dict[str, Any]
    ) -> "GenericNode":
        node = GenericNode.__new__(GenericNode)
        node._init(op, inputs, kw_inputs)

        if not node.lazy_mode:
            node.get()
        return node

    @staticmethod
    def make_const(data, *, lazy_mode=LAZY_MODE) -> "GenericNode":
        node = GenericNode.__new__(GenericNode, data)
        node._init(
            op=None,
            inputs=[],
            kw_inputs={},
            cached_data=data if not isinstance(data, Node) else data.get(),
            lazy_mode=lazy_mode,
        )
        return node

    @property
    def data(self):
        return self.detach()

    @data.setter
    def data(self, node: "Node"):
        if not isinstance(node, Node):
            raise ValueError("data should be of type Node.")
        self.cached_data = node.get()

    def detach(self):
        return GenericNode.make_const(self.get())


class CallNode(Node):
    """Base class for output.
    operation defined by call
    """

    call: Callable[..., Any]

    def __init__(
        self,
        data: Any,
        *args,
        lazy_mode=LAZY_MODE,
        **kwargs,
    ):
        if isinstance(data, CallNode):
            cached_data = data.get()
        else:
            cached_data = data

        self._init(
            None,
            [],
            {},
            *args,
            cached_data=cached_data,
            lazy_mode=lazy_mode,
            **kwargs,
        )

    def info(self, lazy_mode=LAZY_MODE):
        parent_nodes_id = [i.node_id for i in self.parents()]
        node_info = {
            "id": self.node_id,
            "parents": parent_nodes_id,
            "inputs": self.inputs,
            "kw_inputs": self.kw_inputs,
            "num_outputs": self.num_outputs,
            "cached_data": self.cached_data,
            "func_name": self.call.__name__,
        }
        return node_info

    def get(self):
        """Perform the task to materialize the cache."""
        if self.cached_data is not None:
            return self.cached_data
        self.cached_data = self.op.execute(
            self.call,
            *[i.get() if isinstance(i, Node) else i for i in self.inputs],
            **{
                k: v.get() if isinstance(v, Node) else v
                for k, v in self.kw_inputs.items()
            },
        )
        if isinstance(self.cached_data, Node):
            warnings.warn("Nested graph op {} detected!".format(self.cached_data.op))
            self.cached_data = self.cached_data.get()
        return self.cached_data



    def _call_meta(self, call: Callable[..., Any]):
        """
        Get the meta information of the call, so we can retrive
        what class invokes the call.
        """
        if is_bound_method(call):
            calling_class = call.__self__.__class__.__name__
            calling_obj = call.__self__
            call_obj_id = id(call.__self__)
        else:
            calling_class = None
            calling_obj = None
            call_obj_id = None
        meta = {
            "func": call,
            "func_name": call.__name__,
            "func_module": get_module_name(call),
            "calling_class": calling_class,
            "calling_obj": calling_obj,
            "calling_obj_id": call_obj_id,
        }
        self.call_meta = meta

    @staticmethod
    def make_from_op(
        op: Op,
        call: Callable[..., Any],
        inputs: List[Any],
        kw_inputs: Dict[str, Any],
    ) -> "CallNode":
        node = CallNode.__new__(CallNode)
        node.call = call
        node._init(op, inputs, kw_inputs)
        node._call_meta(call)
        if not node.lazy_mode:
            node.get()
        return node

    @staticmethod
    def make_const(
        call: Callable[..., Any], data, *, lazy_mode=LAZY_MODE
    ) -> "CallNode":
        node = CallNode.__new__(CallNode)
        node.call = call
        node._init(
            op=None,
            inputs=[],
            kw_inputs={},
            cached_data=data if not isinstance(data, Node) else data.get(),
            lazy_mode=lazy_mode,
        )
        return node

    def get_call_obj(self):
        return self.call.__self__

    @property
    def data(self):
        return self.detach()

    @data.setter
    def data(self, node: "CallNode"):
        if not isinstance(node, CallNode):
            raise ValueError("data should be of type CallNode.")
        self.cached_data = node.get()

    def detach(self):
        return CallNode.make_const(self.call, self.get())


def graph(output_node: Node):
    """
    Show the graph from the output node.
    """
    # Traverse graph in reverse topological order given the output_node
    graph = get_graph(output_node)
    for g in graph:
        # TODO: might need to change what attributes to show fo a node
        pprint.pprint(g.info())


def get_calling_class_init_params(call: Callable[..., Any]) -> Dict[str, Any]:
    """
    Get the class name and initialization parameters of a class.
    """
    if is_bound_method(call):
        calling_obj = call.__self__
        init_params = calling_obj.get_init_params()
    else:
        init_params = None
    return init_params


def get_rag(output_node: Node):
    """
    Show the calling RAG components from the output node in their calling order.
    Each RAG component will have their class name, as well its initialization params.
    """
    graph = get_graph(output_node)
    rag = []
    for g in graph:
        if hasattr(g, "call_meta"):
            meta = dict(g.call_meta)
            meta["calling_class"] = g.call_meta['calling_class']  # e.g. the class name of the calling object
            meta["calling_class_init_params"] = get_calling_class_init_params(
                g.call_meta["func"]
            )
            meta["calling_class_file_path"] = g.call_meta[
                "calling_obj"
            ].get_class_path()
            meta["calling_class_import_module"] = g.call_meta["calling_obj"].__module__
            meta["func_signature"] = get_func_annotations(meta["func"])
            del meta["func"], meta["calling_obj"]
            rag.append(meta)
    return rag


def get_graph(output_node: Node) -> List[Node]:
    """
    Get the graph from the output node.
    """
    # Traverse graph in reverse topological order given the output_node
    reverse_topo_order = find_topo_sort([output_node])
    return reverse_topo_order


def find_topo_sort(node_list: List[Node]) -> List[Node]:
    """
    Given a list of nodes, return a topological sort list of nodes.
    """
    visited = set()
    topo_order: List[Node] = []

    def dfs(node):
        if node in visited:
            return
        visited.add(node)
        for input in node.parents():
            dfs(input)
        topo_order.append(node)

    for node in node_list:
        dfs(node)

    return topo_order

def get_module_name(call):
    module_name = getattr(call, "__module__", None)
    
    if module_name and module_name != "__main__":
        return module_name
    
    import inspect
    file_path = inspect.getfile(call)
    project_root = os.environ["WORKSPACE_DIR"]

    module_path = os.path.relpath(file_path, project_root)
    module_name = module_path.replace(os.sep, ".").replace(".py", "")

    return module_name


def get_func_annotations(func):
    """
    Get the annotations of a function
    """
    signature = inspect.signature(func)
    params = signature.parameters
    func_annotations = []
    for name, param in params.items():
        param_info = {}
        param_info["parameter"] = name
        param_info["type"] = param.annotation
        param_info["default_value"] = param.default
        param_info["kind"] = param.kind
        func_annotations.append(param_info)
    
    return func_annotations