"""Operator and gradient implementations."""
from typing import Any, Callable


from fluid.core.graph import GenericOp, CallOp

class TextConcat(GenericOp):
    def execute(self, a: str, b: str) -> str:
        return f"{a}{b}"
    
def text_concat(a, b) -> str:
    return TextConcat()(a, b)

class callModule(CallOp):
    def execute(self, call: Callable[..., Any], *args, **kwargs):
        return call(*args, **kwargs)
    
def call_func(call: Callable[..., Any], *args, **kwargs):
    return callModule()(call, *args, **kwargs)