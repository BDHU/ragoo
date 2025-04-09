from typing import Any, Mapping
from copy import deepcopy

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
        
        # make inference server url ,defaults to localhost
        host = kwargs.get('openai_host')
        port = kwargs.get('openai_port')
        openai_api_base = f"http://{host}:{port}/v1"
        
        new_kwargs = deepcopy(kwargs)
        # Remove these keys from new_kwargs so they don't interfere with ChatOpenAI initialization
        new_kwargs.pop('openai_host', None)
        new_kwargs.pop('openai_port', None)
        new_kwargs['openai_api_base'] = openai_api_base
        
        self.llm = ChatOpenAI(
           *args,
           **new_kwargs,
        )
        
    def reset_port(self, port: int):
        raise NotImplementedError("This method is not implemented.")
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ImportError(
                "Please install langchain_community to use this module."
            )
        del self.llm
        init_args = self.get_init_params().get('args')
        init_kwargs = self.get_init_params().get('kwargs')
        host = init_kwargs.get('host')
        openai_api_base = f"http://{host}:{port}/v1"
        new_kwargs = deepcopy(init_kwargs)
        new_kwargs.pop('openai_port', None)
        new_kwargs.pop('openai_host', None)
        new_kwargs['openai_api_base'] = openai_api_base
        self.llm = ChatOpenAI(
           *init_args,
           **new_kwargs,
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