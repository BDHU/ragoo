import re
from typing import Any
import sys, os

import ragoo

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
        return self.format(*args, **kwargs)
    
    @ragoo.make
    def format(self, *args) -> str | list[str]:
        """
        Format a single string or a list of strings with the given template.

        Supports both:
        - format(text, template)
        - format(template, text)

        The template must contain '{' and '}'.
        """
        if len(args) != 2:
            raise ValueError("Expected exactly two arguments: text and template.")

        if isinstance(args[0], str) and "{" in args[0] and "}" in args[0]:
            template, text = args
        elif isinstance(args[1], str) and "{" in args[1] and "}" in args[1]:
            text, template = args
        else:
            raise ValueError("One of the arguments must be a template string containing '{' and '}'.")

        if isinstance(text, list):
            return [template.format(t) for t in text]
        return template.format(text)
    
    @ragoo.make    
    def join(self, elements: list, separator: str="") -> str:
        """
        Joins a list of elements (e.g., passages) with the given separator.
        Defaults to separating elements with two newlines.
        """
        return separator.join(elements)
    
    @ragoo.make
    def concat(self, *args) -> str:
        """
        Concatenates all given arguments into a single string.
        """
        return "".join(map(str, args))
    
    @ragoo.make
    def regex_sub(self, string, pattern, replacement):
        """
        Replaces matching substrings with a new string for all occurrences
        """
        return re.sub(pattern, replacement, string)
