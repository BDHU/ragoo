from typing import List, Any, Mapping, Union
from collections import OrderedDict
from dataclasses import dataclass
import functools, inspect
from functools import wraps

from ragoo.core.graph import Node, GenericNode
from ragoo.core.ops import callModule


@dataclass
class ResponseMetadata:
    """
    Metadata for the final response.
    """
    prompt_tokens: int = 0
    completion_tokens: int = 0
    
    def __post_init__(self):
        self.total_tokens = self.prompt_tokens + self.completion_tokens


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
    Decorator to make a METHOD, use this only for bound method
    """

    @functools.wraps(method)
    def wrapped_method(*args, **kwargs):
        return callModule()(method, *args, **kwargs)

    return wrapped_method


def add(func):
    """
    Decorator to make a FUNCTION, this will NOT work
    for bound method.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        return callModule()(func, *args, **kwargs)

    return wrapper

def batch_to_dict(batch: List[Any], keys: List[str]):
    """
    Convert a batch of items to a dictionary.
    This is a helper function to convert a list of items into a dictionary format.
    """
    if not isinstance(batch, list):
        raise ValueError("Expected a list for the batch.")
    if len(batch) <= 0:
        raise ValueError("Batch cannot be empty.")
    num_elements = len(batch[0])
    if num_elements != len(keys):
        raise ValueError(f"Number of elements in the batch ({num_elements}) does not match the number of keys ({len(keys)}).")
    
    results = OrderedDict()  # Use OrderedDict to maintain the order of keys
    for i, k in enumerate(keys):
        results[k] = [item[i] for item in batch]
    return results

def dict_to_batch(state: Mapping[str, Any]) -> List[List[Any]]:
    """
    Convert a dictionary of lists back to a list of lists (or tuples).
    This is the inverse of `batch_to_dict`.
    """
    if not isinstance(state, dict):
        raise ValueError("Expected a dictionary for the state.")
    
    keys = list(state.keys())
    if not keys:
        return []
    
    # Check all lists in the state have the same length
    length = len(state[keys[0]])
    for k in keys:
        if len(state[k]) != length:
            raise ValueError(f"All lists in the state must have the same length. Key '{k}' has length {len(state[k])}.")

    # Construct the batch
    batch = []
    for i in range(length):
        batch.append([state[k][i] for k in keys])
    
    return batch