from typing import Any

import ragoo

class Generator:
    def __init__(
        self,
        model,
        API_KEY=None,
    ) -> None:
        self.model = model
        self.API_KEY = API_KEY
    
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
        if model is None and model_name is None:
            raise ValueError("Either model or model_name must be provided")
        import google.generativeai as genai
        if model is None:
            self.model_name = model_name
            model = genai.GenerativeModel(model_name=model_name, system_instruction=system_instruction)
        super().__init__(model=model, API_KEY=API_KEY)
        genai.configure(api_key=self.API_KEY)

    @ragoo.make
    def generate(
        self,
        prompt: str,
    ):
        model = self.model
        response = model.generate_content(prompt)
        return response.text