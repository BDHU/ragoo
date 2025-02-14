import functools, inspect
from functools import wraps

from ragoo.core.graph import Node, GenericNode
from ragoo.core.ops import callModule


def make_input(*args):
    """Turn inputs into a single list so materialize() can work properly"""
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


def method_decorator(decorator):
    @functools.wraps(decorator)
    def wrapper(method):
        @functools.wraps(method)
        def bound_method(self, *args, **kwargs):
            return decorator(method.__get__(self, type(self)))(*args, **kwargs)

        return bound_method

    return wrapper


@method_decorator
def make(method):
    """
    Decorator to make a method, use this only for bound method
    """

    @functools.wraps(method)
    def wrapped_method(*args, **kwargs):
        return callModule()(method, *args, **kwargs)

    return wrapped_method


def add(func):
    """
    Decorator to make a function, this will NOT work
    for bound method.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        return callModule()(func, *args, **kwargs)

    return wrapper
