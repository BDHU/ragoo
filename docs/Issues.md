# Issues

This doc collects issue and potential TODOs for RAGOO.

## Nested operators

Currently, we support limited nested operators. A nested operator looks like the following:

```python
import sys, os, time

sys.path.append(os.environ['WORKSPACE_DIR'])

import ragoo

@ragoo.make
def step_1():
    print("step 1 print")
    return 'step 1 finished'

@ragoo.make
def step_2(s_1):
    print("Sleeping for 2 seconds...")
    return f"{s_1} -> step 2"

@ragoo.make
def step_3(s_1):
    s_1 = step_1()
    s_2 = step_2(s_1)
    return s_2

print('show graph')
ragoo.graph(s_3)
```

The output will only display nodes `step_3` and `step_1`, excluding `step_2`. This occurs because each `ragoo.make` function only considers its function arguments as inputs, ignoring the function body. Consequently, encapsulating one `ragoo.make` function within another prevents the inner function from being incorporated into the computational graph. Note we do support nested operations, but graph capture will be limited.

## Graph Break

Currently, we can't handle graph breaks in our code. A graph break means performing *out-of-graph* operation on *in-graph* node.
The following example shows the example:

```python
import sys, os, time

sys.path.append(os.environ['WORKSPACE_DIR'])

import ragoo

@ragoo.make
def step_1():
    print("step 1 print")
    return 'step 1 finished'

@ragoo.make
def step_2(s_1):
    print("Sleeping for 2 seconds...")
    return f"{s_1} -> step 2"

s_1 = step_1().get()
if "2" in s_1:
    s_2_input = "x" + s_1
else:
    s_2_input = "y" + s_1
s_2 = step_2(s_2_input)

print('show graph')
ragoo.graph(s_2)
```

In this example, the input to `step_2` depends on the output of `step_1`. To evaluate `step_1`'s output, it must be materialized to calculate `s_2_input`. However, since calculating `s_2_input` is an out-of-graph operation, the result is a `string` rather than a `Node`. Therefore, `step_2` cannot infer that `step_2_input` is derived from `s_1`, leading `ragoo.graph(s_2)` to display only a single node in the computational graph, which is `step_2`, excluding `step_1`.

One potential solution is to make `string` an in-graph data type, which would require implementing a data type that replicates all the functions of `str`. However, this would likely make the computational graph larger and more complex, as all text operations would be captured.

For now, a quick fix would be to implement all RAG functions as `ragoo.make` functions and avoid graph-breaking operations as much as possible.

We may also use more complex graph capturing mechanisms to circumvent this issue.

## Dynamic Computational Graph

Currently, the graph capturing is executed eagerly, which means the structure of the computational graph depends on the execution flow. Therefore, if an application's workflow is input-dependent, the computational graph will vary accordingly, resulting in a non-fixed computational graph.


## Seperate decorators for function and bound method

Currently, we need two different decorators for `function` and `bound method`. This is due to that decorating class methods before the class object is initialized will result in the method being labeled as `function`. This makes it hard when we reverse the computational graph and want to derive what RAG component a node belongs to. Therefore, for `function`, we will use `ragoo.add`, and for `bound method`, we will use `ragoo.make` for now.


## Fixing TQDM Issues in VLLM Over SSH

### 1. Modify `safetensors_weights_iterator`
- Navigate to `vllm/model_executor/model_loader/weight_utils.py`.
- Locate the function `safetensors_weights_iterator`.
- Insert the following line:
    ```python
    enable_tqdm = False  # INSERT THIS LINE
    for st_file in weight_utils.tqdm
    ```
    
### 2. Modify `capture_model` in `GPUModelRunnerBase`
- Navigate to `vllm/worker/model_runner.py`.
- Inside the class `GPUModelRunnerBase`, locate the function `capture_model`.
- Find the comment:

  ```python
  # Only rank 0 should print progress bar during capture
- Modify the `cudagraph_capture_sizes` lines as follows:

  ```python
    # Only rank 0 should print progress bar during capture
    cudagraph_capture_sizes = (
        self.vllm_config.compilation_config.cudagraph_capture_sizes
        if get_tensor_model_parallel_rank() == 0 
        else self.vllm_config.compilation_config.cudagraph_capture_sizes
    )
    for batch_size in cudagraph_capture_sizes:
  ```

## **vLLM and Declaring Functions**
When we import functions, if `vLLM` is declared at a global scope, it gets **reinitialized**, leading to a **CUDA Out of Memory (OOM) error**.  

Additionally, if we declare functions **inside another function**, we encounter errors because the way we are importing prevents them from being found.

## **Solution**
The correct approach is to follow the pattern used in `run_vllm.py`:
1. **Declare all graph functions outside any method.**  
2. **Initialize `vLLM` inside the method** instead of at the global scope.  

This prevents unnecessary reinitialization and avoids import-related errors.