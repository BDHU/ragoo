"""Operator and gradient implementations."""
from typing import Any

import torch.nn as nn

from fluid.graph import TextOp, OutputOp

class TextConcat(TextOp):
    def execute(self, a: str, b: str) -> str:
        return f"{a}{b}"
    
def text_concat(a, b) -> str:
    return TextConcat()([a, b])

class callModule(OutputOp):
    def execute(self, endpoint: Any, *args):
        return endpoint(*args)
    
def call_endpoint(endpoint, *args):
    return callModule()(endpoint, args)