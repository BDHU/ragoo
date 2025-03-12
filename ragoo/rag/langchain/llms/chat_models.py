from typing import Any, Mapping

import ragoo
from ragoo import Generator

class LangchainChatOpenAI(Generator):
    def __init__(self, *args: Any, **kwargs: Mapping[str, Any]):
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ImportError(
                "Please install langchain_community to use this module."
            )
        self.set_init_params(
            *args,
            **kwargs,
        )
        self.llm = ChatOpenAI(
           *args,
           **kwargs,
        )
    
    @ragoo.make
    def invoke(self, *args: Any, **kwargs: Mapping[str, Any]):
        return self.llm.invoke(*args, **kwargs)
    
    @ragoo.make
    def batch(self, *args: Any, **kwargs: Mapping[str, Any]):
        return self.llm.batch(*args, **kwargs)