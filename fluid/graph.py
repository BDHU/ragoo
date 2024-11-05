from typing import Optional, List, Any, Tuple

import torch.nn as nn


LAZY_MODE = True
NODE_COUNTER = 0

class Op:
    """Operator definition."""
    
    def __call__(self, *args, **kwargs):
        raise NotImplementedError("Op.__call__() should be implemented by subclasses.")
    
    def execute(self, *args, **kwargs):
        """Perform computation of the operator."""
        raise NotImplementedError("Op.execute() should be implemented by subclasses.")

class TextOp(Op):
    """String-related operator."""
    
    def __call__(self, *args):
        return Text.make_from_op(self, *args)
    
class OutputOp(Op):
    """Module-related operator."""
    
    def __call__(self, *args):
        return Output.make_from_op(self, *args)

class GenericOp(Op):
    """General-purpose operator"""

    def __call__(self, *args):
        return Generic.make_from_op(self, *args)

class Value:
    """A value node in the computational graph."""
    
    # trace of computational graph
    op: Optional[Op]
    inputs: List["Value"]
    
    # caching for dynamic computation
    cached_data: Optional[Any]
    lazy_mode: bool
    
    def _init(
        self,
        op: Optional[Op],
        inputs: List["Value"],
        *args,
        num_outputs: int = 1,
        cached_data: List[object] = None,
        lazy_mode: Optional[bool] = None,
    ):
        global NODE_COUNTER
        NODE_COUNTER += 1
        if lazy_mode is None:
            lazy_mode = any(i.lazy_mode for i in inputs)
        self.op = op
        self.inputs = inputs
        self.num_outputs = num_outputs
        self.cached_data = cached_data
        self.lazy_mode = lazy_mode
        self.args = args
    
    def __del__(self):
        global NODE_COUNTER
        NODE_COUNTER -= 1
    
    def materialize(self):
        """Perform the task to materialize the cache."""
        if self.cached_data is not None:
            return self.cached_data
        self.cached_data = self.op.execute(
            *[i.materialize() for i in self.inputs],
            *self.args,
        )
        return self.cached_data
    
    def is_leaf(self):
        # TODO: might need to change the name, depends on whether we
        # have a DAG or not.
        return self.op is None
    
    @classmethod
    def make_const(cls, data, *, lazy_mode=LAZY_MODE) -> "Value":
        value = cls.__new__(cls)
        value._init(
            op=None,
            inputs=[],
            cached_data=data
            if not isinstance(data, Value)
            else data.materialize(),
            lazy_mode=lazy_mode,
        )
        return value
    
    @classmethod
    def make_from_op(cls, op: Op, inputs: List["Value"]) -> "Value":
        value = cls.__new__(cls)
        value._init(op, inputs)
        
        if not value.lazy_mode:
            value.materialize()
        return value
    
class Generic(Value):
    """General-purpose class."""
    
    def __init__(
        self,
        data: Any,
        *args,
        lazy_mode=LAZY_MODE,
        **kwargs,
    ):
        if isinstance(data, Value):
            cached_data = data.materialize()
        else:
            cached_data = data
            
        # self.endpoint = endpoint
        # self.args = args
            
        self._init(
            op=None,
            inputs=[],
            cached_data=cached_data,
            lazy_mode=lazy_mode,
        )
    
    @staticmethod
    def make_from_op(op: Op, inputs: List["Value"], *args) -> "Generic":
        output = Generic.__new__(Generic)
        output._init(op, inputs, *args)
        
        if not output.lazy_mode:
            output.materialize()
        return output
    
    @staticmethod
    def make_const(data, *, lazy_mode=LAZY_MODE) -> "Generic":
        value = Generic.__new__(Generic, data)
        value._init(
            op=None,
            inputs=[],
            cached_data=data
            if not isinstance(data, Value)
            else data.materialize(),
            lazy_mode=lazy_mode,
        )
        return value
    
    @property
    def data(self):
        return self.detach()
    
    @data.setter
    def data(self, value: "Value"):
        if not isinstance(value, Value):
            raise ValueError("data should be of type Value.")
        self.cached_data = value.materialize()
    
    def detach(self):
        return Generic.make_const(self.materialize())
    
    def __repr__(self):
        return self.materialize().__repr__()

class Text(Value):
    """String-related value."""
    
    def __init__(
        self,
        data: str,
        *,
        lazy_mode=LAZY_MODE,
        **kwargs,
    ):
        if isinstance(data, Text):
            cached_data = data.materialize()
        else:
            cached_data = data
            
        self._init(
            op=None,
            inputs=[],
            cached_data=cached_data,
            lazy_mode=lazy_mode,
        )
    
    @staticmethod
    def make_from_op(op: Op, inputs: List["Value"]) -> "Text":
        value = Text.__new__(Text)
        value._init(op, inputs)
        
        if not value.lazy_mode:
            value.materialize()
        return value
    
    @staticmethod
    def make_const(data: str, *, lazy_mode=LAZY_MODE) -> "Text":
        value = Text.__new__(Text)
        value._init(
            op=None,
            inputs=[],
            cached_data=data
            if not isinstance(data, Value)
            else data.materialize(),
            lazy_mode=lazy_mode,
        )
        return value
    
    @property
    def data(self):
        return self.detach()
    
    @data.setter
    def data(self, value: "Text"):
        if not isinstance(value, Text):
            raise ValueError("data should be of type Text.")
        self.cached_data = value.materialize()
    
    def detach(self):
        """Create a new string that shares the data but detaches from the graph."""
        return Text.make_const(self.materialize())
    
    def __repr__(self):
        return self.materialize().__str__()
    
    
class Output(Value):
    """Base class for output."""
    
    def __init__(
        self,
        data: Any,
        *,
        lazy_mode=LAZY_MODE,
        **kwargs,
    ):
        if isinstance(data, Output):
            cached_data = data.materialize()
        else:
            cached_data = data
            
        # self.endpoint = endpoint
        # self.args = args
            
        self._init(
            op=None,
            inputs=[],
            cached_data=cached_data,
            lazy_mode=lazy_mode,
        )
    
    @staticmethod
    def make_from_op(op: Op, inputs: List["Value"], *args) -> "Output":
        output = Output.__new__(Output)
        output._init(op, inputs, *args)
        
        if not output.lazy_mode:
            output.materialize()
        return output
    
    @staticmethod
    def make_const(endpoint: Any, data, *, lazy_mode=LAZY_MODE) -> "Output":
        value = Output.__new__(Output, endpoint)
        value._init(
            op=None,
            inputs=[],
            cached_data=data
            if not isinstance(data, Value)
            else data.materialize(),
            lazy_mode=lazy_mode,
        )
        return value
    
    @property
    def data(self):
        return self.detach()
    
    @data.setter
    def data(self, value: "Output"):
        if not isinstance(value, Output):
            raise ValueError("data should be of type Output.")
        self.cached_data = value.materialize()
        
    @property
    def endpoint(self):
        return self.endpoint
    
    @endpoint.setter
    def endpoint(self, endpoint: nn.Module):
        self.endpoint = endpoint
    
    def detach(self):
        return Output.make_const(self.endpoint, self.materialize())
    
    def __repr__(self):
        return self.materialize().__repr__()