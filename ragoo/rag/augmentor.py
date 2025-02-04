from typing import Any
import sys, os

import torch

import ragoo
from ragoo import Node

class Augmenter:
    def __init__(
        self,
        *args: Any,
        **kwargs: Any
    ) -> None:
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }
        self.args = args
        self.kwargs = kwargs
    
    def get_init_params(self):
        """
        Get the initial parameters, we should be able to create the same object based
        on the parameters returned by this function.
        """
        return self.init_params
    
    def get_class_path(self):
        """
        Get the abs file path for the object class
        """
        return os.path.abspath(sys.modules[self.__module__].__file__)
    
    def __call__(
        self,
        *args: Any,
        **kwargs: Any
    ) -> Any:
        raise NotImplementedError("__call__ method not implemented")
    
    @ragoo.make
    def format(
        self,
        text: str,
        template: str,
    ):
        """
        Format the text with the template.
        """
        return template.format(text)