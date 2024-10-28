from typing import Optional, List, Any, Tuple

import fluid

LAZY_MODE = False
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
    
    def __call__(self, *args, **kwargs):
        return Value.make_from_op(self, args, kwargs)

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
        *,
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
    
    def __del__(self):
        global NODE_COUNTER
        NODE_COUNTER -= 1
    
    def materialize(self):
        """Perform the task to materialize the cache."""
        if self.cached_data is not None:
            return self.cached_data
        self.cached_data = self.op.execute(
            *[i.materialize() for i in self.inputs]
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
            cached_data=data,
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
    

class Text(Value):
    """String-related value."""
    
    def __init__(
        self,
        data: str,
        *,
        lazy_mode=LAZY_MODE,
        **kwargs,
    ):
        if not isinstance(data, str):
            raise ValueError("data should be of type StringValue.")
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
            cached_data=data,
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