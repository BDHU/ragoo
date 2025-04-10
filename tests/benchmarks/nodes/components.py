import sys, os
import aiohttp
import asyncio

sys.path.append(os.environ["WORKSPACE_DIR"])


import ragoo
from ragoo import Augmenter, Generator


class AugmenterRAGOO(Augmenter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }

    def get_init_params(self):
        return self.init_params

    def get_class_path(self):
        return os.path.abspath(sys.modules[self.__module__].__file__)

    @ragoo.make
    def generate_prompt(self, passages):
        prompt = "What is your opinion on the following passages: {}".format(
            "\n\n".join(passages)
        )
        return prompt


class LLaMaCPP(Generator):
    def __init__(self, *args, **kwargs):
        """
        cd /home/luis/llama.cpp
        CUDA_VISIBLE_DEVICES=0 ./build/bin/llama-server \
            --model /home/luis/llama3.1-8b/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
            -np 32 \
            --n-gpu-layers 100 \
            --flash-attn \
            -n 128 \
            -c 8192 \
            -b 512
        """
        super().__init__(*args, **kwargs)
        self.init_params = {
            "args": args,
            "kwargs": kwargs,
        }
        self.url = "http://127.0.0.1:8080/completion"

    def get_init_params(self):
        return self.init_params

    def get_class_path(self):
        return os.path.abspath(sys.modules[self.__module__].__file__)

    @ragoo.make
    def generate_response(self, query):
        def generate_payload(query):
            return {
                "model": "llama3.1:8b",
                "prompt": query,
                "max_tokens": 128,
                "temperature": 0.0,
            }

        async def fetch(session, query):
            payload = generate_payload(query)
            async with session.post(self.url, json=payload) as response:
                return await response.json()

        async def batch_infer(queries):
            async with aiohttp.ClientSession() as session:
                tasks = [fetch(session, query) for query in queries]
                responses = await asyncio.gather(*tasks)
            return responses

        if isinstance(query, str):
            query = [query]

        return asyncio.run(batch_infer(query))
