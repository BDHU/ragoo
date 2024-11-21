from fluid import GenericNode
from fluid.core.graph import Node
from fluid.core.ops import callModule

import vllm
from vllm import SamplingParams, LLM
    
def call_vllm(llm, prompts, sampling_params, *args, **kwargs):
    # prompts = [prompts]
    return callModule()(llm, prompts, sampling_params, *args, **kwargs)

class VLLM():
    def __init__(
        self,
        model,
    ):
        self.model = model
        self.llm = LLM(model=self.model)
    
    def generate(
        self,
        prompts: Node,
        sampling_params: SamplingParams,
        *args,
        **kwargs,
    ):
        output = call_vllm(self.llm.generate, prompts, sampling_params, *args, **kwargs)
        return output
