from functools import wraps

from ragoo.core.graph import Node, GenericNode
from ragoo.core.ops import callModule

def make_input(*args):
    """Turn inputs into a single list so materializa() can work properly"""
    return [GenericNode(arg) if not isinstance(arg, Node) else arg for arg in args]

def get_nodes(*args, **kwargs):
    """Get all nodes from the input arguments"""
    nodes = []
    for arg in args:
        if isinstance(arg, Node):
            nodes.append(arg)
    for arg in kwargs.values():
        if isinstance(arg, Node):
            nodes.append(arg)
    return nodes

def make(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        return callModule()(func, *args, **kwargs)
    return wrapper
