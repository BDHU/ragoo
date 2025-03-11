from typing import Optional, List, Dict, Any, Mapping
from pydantic import Field

from langchain_community.llms.vllm import VLLM

import ragoo
from ragoo import Generator

class LangchainVLLM(Generator):
    
    def __init__(
        self,
        *args: Any,
        **kwargs: Mapping[str, Any],
    ):
        self.llm = VLLM(*args, **kwargs)
    
    @ragoo.make
    def invoke(self, *args: Any, **kwargs: Mapping[str, Any]) -> Any:
        return self.llm.invoke(*args, **kwargs)