from ragoo import make
from ragoo.rag.generate import Generator

import vllm

class VLLM(Generator):
    def __init__(
        self,
        llm: vllm.LLM,
    ) -> "VLLM":
        self.init_params = {
            "llm": llm,
        }
        self.llm = llm
    
    def get_init_params(self):
        return self.init_params
    
    @make
    def generate(
        self,
        *args,
        **kwargs,
    ):
        """
        Generate text from the vLLM model. All params forwarded to vllm.LLM.generate.
        """
        output = self.llm.generate(*args, **kwargs)
        return output
