from fluid.graph import Value, Generic

def make_input(*args):
    """Turn inputs into a single list so materializa() can work properly"""
    return [Generic(arg) if not isinstance(arg, Value) else arg for arg in args]
