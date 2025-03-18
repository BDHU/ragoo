from typing import Optional, Dict, Any, Union

from ragoo import make
from ragoo.rag.generate import Generator

from vllm import LLM
from vllm.engine.arg_utils import (HfOverrides, TaskOption, PoolerConfig)

class VLLM(Generator):
    def __init__(
        self,
        model: str,
        tokenizer: Optional[str] = None,
        tokenizer_mode: str = "auto",
        skip_tokenizer_init: bool = False,
        trust_remote_code: bool = False,
        allowed_local_media_path: str = "",
        tensor_parallel_size: int = 1,
        dtype: str = "auto",
        quantization: Optional[str] = None,
        revision: Optional[str] = None,
        tokenizer_revision: Optional[str] = None,
        seed: int = 0,
        gpu_memory_utilization: float = 0.9,
        swap_space: float = 4,
        cpu_offload_gb: float = 0,
        enforce_eager: Optional[bool] = None,
        max_seq_len_to_capture: int = 8192,
        disable_custom_all_reduce: bool = False,
        disable_async_output_proc: bool = False,
        hf_overrides: Optional[HfOverrides] = None,
        mm_processor_kwargs: Optional[Dict[str, Any]] = None,
        # After positional args are removed, move this right below `model`
        task: TaskOption = "auto",
        override_pooler_config: Optional[PoolerConfig] = None,
        compilation_config: Optional[Union[int, Dict[str, Any]]] = None,
        **kwargs,
    ) -> None:
        self.init_params = {
            "model": model,
            "tokenizer": tokenizer,
            "tokenizer_mode": tokenizer_mode,
            "skip_tokenizer_init": skip_tokenizer_init,
            "trust_remote_code": trust_remote_code,
            "allowed_local_media_path": allowed_local_media_path,
            "tensor_parallel_size": tensor_parallel_size,
            "dtype": dtype,
            "quantization": quantization,
            "revision": revision,
            "tokenizer_revision": tokenizer_revision,
            "seed": seed,
            "gpu_memory_utilization": gpu_memory_utilization,
            "swap_space": swap_space,
            "cpu_offload_gb": cpu_offload_gb,
            "enforce_eager": enforce_eager,
            "max_seq_len_to_capture": max_seq_len_to_capture,
            "disable_custom_all_reduce": disable_custom_all_reduce,
            "disable_async_output_proc": disable_async_output_proc,
            "hf_overrides": hf_overrides,
            "mm_processor_kwargs": mm_processor_kwargs,
            "task": task,
            "override_pooler_config": override_pooler_config,
            "compilation_config": compilation_config,
            **kwargs,
        }
        self.llm = LLM(
            model=model,
            tokenizer=tokenizer,
            tokenizer_mode=tokenizer_mode,
            skip_tokenizer_init=skip_tokenizer_init,
            trust_remote_code=trust_remote_code,
            allowed_local_media_path=allowed_local_media_path,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            quantization=quantization,
            revision=revision,
            tokenizer_revision=tokenizer_revision,
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
            swap_space=swap_space,
            cpu_offload_gb=cpu_offload_gb,
            enforce_eager=enforce_eager,
            max_seq_len_to_capture=max_seq_len_to_capture,
            disable_custom_all_reduce=disable_custom_all_reduce,
            disable_async_output_proc=disable_async_output_proc,
            hf_overrides=hf_overrides,
            mm_processor_kwargs=mm_processor_kwargs,
            task=task,
            override_pooler_config=override_pooler_config,
            compilation_config=compilation_config,
            **kwargs,
        )
    
    def get_init_params(self):
        return self.init_params
    
    @make
    def generate(
        self,
        *args: Any,
        **kwargs: Any,
    ):
        """
        Generate text from the vLLM model. All params forwarded to vllm.LLM.generate.
        """
        output = self.llm.generate(*args, use_tqdm=False, **kwargs)
        return output

    @make
    def chat(
        self,
        *args: Any,
        **kwargs: Any,
    ):
        """
        Chat with the vLLM model. All params forwarded to vllm.LLM.chat.
        """
        output = self.llm.chat(*args, use_tqdm=False, **kwargs)
        return output