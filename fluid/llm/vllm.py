from fluid.graph import OutputOp
from fluid import Text, Output
from fluid.ops import call_endpoint, OutputOp

import vllm
from vllm import SamplingParams

class VLLMCallModule(OutputOp):
    def execute(self, prompts, llm, sampling_params, *args):
        return llm.generate(prompts, sampling_params)
    
def call_vllm(llm, prompts, sampling_params, *args):
    prompts = [prompts]
    return VLLMCallModule()(prompts, llm, sampling_params, *args)
    

class LLM():
    def __init__(
        self,
        model,
    ):
        self.model = model
        self.llm = vllm.LLM(model=self.model)
    
    def generate(
        self,
        prompts,
        sampling_params: SamplingParams = None,
    ):
        prompts = Text(prompts)
        output = call_vllm(self.llm, prompts, sampling_params)
        return output
