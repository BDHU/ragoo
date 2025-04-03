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
    def batch(
        self,
        states: Mapping[str, Any],
        *args: Any,
        **kwargs: Mapping[str, Any]
    ) -> Any:
        grader_prompts = states['grader_prompts']
        queries = states['queries']
        docs = states['docs'] if 'docs' in states else None
        results = self.llm.batch(grader_prompts)
        return {
            'grader_outputs': results,
            'queries': queries,
            'docs': docs,
        }