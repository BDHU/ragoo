from typing import Any, Mapping

import ragoo
from ragoo import Retriever

class LangchainDuckDuckGoSearchResults(Retriever):
    def __init__(self, *args: Any, **kwargs: Mapping[str, Any]):
        super().__init__(*args, **kwargs)
        self.set_init_params(*args, **kwargs)
        try:
            from langchain_community.tools import DuckDuckGoSearchResults
        except ImportError:
            raise ImportError(
                "Please install langchain_community to use this module."
            )
        self.web_search_tool = DuckDuckGoSearchResults(*args, **kwargs)
        
    @ragoo.make
    def invoke(self, *args: Any, **kwargs: Mapping[str, Any]) -> Any:
        return self.web_search_tool.invoke(*args, **kwargs)