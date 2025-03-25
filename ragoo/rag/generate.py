from typing import Any, Mapping
import sys, os

import torch

from transformers import AutoModelForCausalLM

import ragoo

class Generator:
    def __init__(
        self,
        model,
        API_KEY=None,
        **kwargs: Mapping[str, Any],
    ) -> None:
        self.model = model
        self.API_KEY = API_KEY
    
    def set_init_params(self, *args: Any, **kwargs: Mapping[str, Any]):
        """
        Set the initial parameters for the retriever.
        This method is used to set the parameters that are used to initialize the retriever.
        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.
        """
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }
    
    def get_init_params(self):
        """
        Get the initial parameters, we should be able to create the same object based
        on the parameters returned by this function.
        """
        raise NotImplementedError("get_init_params method not implemented")
    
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
        return self.generate(*args, **kwargs)
    
    def generate(
        self,
        *args: Any,
        **kwargs: Any
    ):
        raise NotImplementedError("generate method not implemented")
    
class GoogleGenerator(Generator):
    def __init__(
        self,
        API_KEY,
        model=None,
        model_name="gemini-1.5-flash",
        system_instruction=None
    ) -> None:
        self.init_params = {
            "API_KEY": API_KEY,
            "model": model,
            "model_name": model_name,
            "system_instruction": system_instruction,
        }
        if model is None and model_name is None:
            raise ValueError("Either model or model_name must be provided")
        import google.generativeai as genai
        self.system_instruction = system_instruction
        if model is None:
            self.model_name = model_name
            model = genai.GenerativeModel(model_name=model_name, system_instruction=system_instruction)
        super().__init__(model=model, API_KEY=API_KEY)
        genai.configure(api_key=self.API_KEY)
    
    def get_init_params(self):
        """
        Get the initial parameters, we should be able to create the same object based
        on the parameters returned by this function.
        """
        return self.init_params

    @ragoo.make
    def generate(
        self,
        prompt: str,
        text_only: bool=True,
    ):
        model = self.model
        response = model.generate_content(prompt)
        return response.text if text_only else response

class HFGenerator(Generator):
    def __init__(
        self,
        tokenizer=None,
        model=None,
    ) -> None:
        self.init_params = {
            "model": model,
            "tokenizer": tokenizer,
        }
        self.model_name = model.config._name_or_path
        if self.model_name is None:
            raise ValueError("Either model or model_name must be provided")
        self.tokenizer = tokenizer
        model.eval()
        super().__init__(model=model)
    
    def get_init_params(self):
        """
        Get the initial parameters, we should be able to create the same object based
        on the parameters returned by this function.
        """
        return self.init_params

    @ragoo.make
    def generate(
        self,
        *args,
        **kwargs,
    ):
        model = self.model
        response = model.generate(*args, **kwargs)
        return response

    def __call__(self, *args, **kwargs):
        return self.generate(*args, **kwargs)
    
    def device(self):
        return self.model.device