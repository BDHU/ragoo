import sys, os

import torch
import time
from transformers.utils import logging
from typing import Dict, Union, List, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache
from transformers.tokenization_utils_base import BatchEncoding
from itertools import chain
from semantic_text_splitter import TextSplitter
from .retrieval import DenseRetriever, FaissIndex
from typing import Dict, List, Union
from .prompt import en_prompts, zh_prompts
import os 
import json
import tiktoken
import copy
from typing import Any, Mapping
import numpy as np
# from minference import MInference

from transformers.utils import logging as hf_logging
hf_logging.disable_progress_bar()

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from ragoo import GoogleGenerator, HFGenerator, ChromaRetriever, Generator, Retriever, Augmenter
from ragoo.utils import ResponseMetadata

logger = logging.get_logger(__name__)          

def merge_inputs(inputs1: BatchEncoding, inputs2: BatchEncoding) -> BatchEncoding:

    merged_input_ids = torch.cat([inputs1['input_ids'], inputs2['input_ids']], dim=1)
    merged_attention_mask = torch.cat([inputs1['attention_mask'], inputs2['attention_mask']], dim=1)
    
    merged_inputs = BatchEncoding({
        'input_ids': merged_input_ids,
        'attention_mask': merged_attention_mask
    })
    return merged_inputs


class DenseRetrieverWrapper(DenseRetriever):
    @torch.no_grad()
    @ragoo.make
    def search(
        self,
        queries,
        hits:Optional[int]=None
    ):
        
        start = time.monotonic()
        # comes into the form return [query, retrieval_queries]
        queries = [query[0] for query in queries]
        retrieved_results = [query[1] for query in queries]
        
        if hits is None:
            hits = self.hits
    
        assert self._index is not None, "Make sure there is an indexed corpus!"

        scores_list = []
        indices_list = []
        for q in queries:
            embeddings = self.encode(q, field="query").cpu().numpy().astype(np.float32, order="C")
            scores, indices = self._index.search(embeddings, hits)
            scores_list.append(scores.tolist())
            indices_list.append(indices.tolist())

        print(f"----- search() -----")
        print(f"batch size: {len(queries)}")
        print(f"search() took {time.monotonic() - start} seconds")
        return [[q, s, i] for q, s, i in zip(queries, scores_list, indices_list)]

class MemoAugmenter(Augmenter):
    
    @ragoo.make
    def prepare_generation_query(self, topk):
        # return query, knowledge
        query = [d[0] for d in topk]
    
    @ragoo.make
    def prepare_retrieval_query(self, surrogate_queries):
        # get return [query, text_span, surrogate_query]
        start = time.monotonic()
        query = [d[0] for d in surrogate_queries]
        text_spans = [d[1] for d in surrogate_queries]
        surrogate_queries = [d[2] for d in surrogate_queries]
        
        retrieval_queries = []
        for text_span, surrogate_query in zip(text_spans, surrogate_queries):
            retrieval_query = text_span.split("\n") + surrogate_query.split("\n")
            retrieval_query = [q for q in retrieval_query if len(q.split()) > 3]
            retrieval_queries.append(retrieval_query)
        for i, retrieval_query in enumerate(retrieval_queries):
            retrieval_queries[i].append(query[i])
        return [[q, r] for q, r in zip(query, retrieval_queries)]

class Model(Generator):
    def __init__(
        self, 
        model_name_or_path: str, 
        cache_dir: str="",
        access_token: str="",
        beacon_ratio: int=None,
        load_in_4bit: bool=False,
        enable_flash_attn: bool=True,
        device: int=None,
    ):
        self.set_init_params(
            model_name_or_path=model_name_or_path,
            cache_dir=cache_dir,
            access_token=access_token,
            beacon_ratio=beacon_ratio,
            load_in_4bit=load_in_4bit,
            enable_flash_attn=enable_flash_attn,
            device=device,
        )
        # make device
        device = f"cuda:{device}" if device else None

        if torch.cuda.is_available() and device is None:
            device = torch.device("cuda")
        elif device is None:
            device = torch.device("cpu")

        if enable_flash_attn:
            if model_name_or_path.find("mistral") != -1:
                attn_implementation = "sdpa"
            else:
                attn_implementation = "flash_attention_2"
        else:
            attn_implementation = None

        if model_name_or_path.find("memorag") == -1:
            load_in_4bit = True

        self.model_kwargs = {
            "cache_dir": cache_dir,
            "token": access_token,
            "device_map": {"": device},
            "attn_implementation": attn_implementation,
            "torch_dtype": torch.bfloat16,
            "trust_remote_code": True,
        }
        self.model_name_or_path = model_name_or_path

        if load_in_4bit:
            quant_config = BitsAndBytesConfig(
                    load_in_4bit=load_in_4bit
                )
            self.model_kwargs["quantization_config"] = quant_config

        if beacon_ratio and model_name_or_path.find("memorag") != -1:
            self.model_kwargs["beacon_ratio"] = [beacon_ratio]

        # tokenizer_kwargs = {
        #     # "cache_dir": cache_dir,
        #     "token": access_token,
        #     "padding_side": "left",
        #     "trust_remote_code": True,
        # }

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )
        self.tokenizer.padding_side = 'left'

        # self.model = AutoModelForCausalLM.from_pretrained(
        #     model_name_or_path, 
        #     **self.model_kwargs
        # ).eval()

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            # device_map='auto',
            device_map=device,
            attn_implementation='flash_attention_2',
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            # beacon_ratio=[4],
            # beacon_attn='full-coverage',
            # **self.model_kwargs
        ).eval()

        logger.info(f"Model loaded from {model_name_or_path}")

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def ids2text(
        self,
        inputs,
        **generation_kwargs
    ) -> str:
        outputs = self.model.generate(
            **inputs, 
            **generation_kwargs, 
            pad_token_id=self.tokenizer.eos_token_id
        )

        decoded_output = self.tokenizer.batch_decode(
            outputs[:, inputs["input_ids"].shape[1]:], 
            skip_special_tokens=True
        )

        return decoded_output

    def template2ids(
        self,
        templates: List, 
        remove_symbol=None
    ):
        if isinstance(templates, str):
            templates = [templates]
        
        batch_prompts = []
        for template in templates:
            to_encode = self.tokenizer.apply_chat_template(
                template,
                tokenize=False,
                add_generation_prompt=True
            )
            if remove_symbol:
                to_encode = to_encode.replace(remove_symbol, "")
            batch_prompts.append(to_encode)

        inputs = self.tokenizer(
            batch_prompts, 
            add_special_tokens=False, 
            return_tensors="pt", 
            padding=True
        ).to(self.model.device)

        return inputs

    # def minference_patch(self, model_type:str="meta-llama/Meta-Llama-3.1-8B-Instruct"):
    #     minference_patch = MInference("minference", model_type)
    #     self.model=minference_patch(self.model)

    def reload_model(self):
        # TODO 
        del self.model
        torch.cuda.empty_cache()
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path, 
            **self.model_kwargs
        ).eval()


    @ragoo.make
    def generate(
        self, 
        prompts: Union[str, List[str]], 
        max_new_tokens: int = 256,
        temperature: float = None,
        top_p: float = None,
        do_sample: bool = False,
        repetition_penalty:float=1.0
    ) -> Union[str, List[str]]:

        start = time.monotonic()
        if isinstance(prompts, str):
            prompts = [prompts]

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "temperature": temperature,
            "top_p": top_p,
            "repetition_penalty": repetition_penalty
        }

        inputs = []
        for prompt in prompts:
            inputs.append([{"role": "user", "content": prompt}])
        inputs = self.template2ids(inputs)
        outputs = self.ids2text(inputs, **generation_kwargs)
        
        print(f"----- Model.generate() -----")
        print(f"batch size: {len(prompts)}")
        print(f"Model.generate() took {time.monotonic() - start} seconds")
        
        inputs_ids = inputs['input_ids']
        total_prompt_tokens = sum([inputs_ids[i].numel() for i in range(inputs_ids.size(0))])
        total_completion_tokens = sum([len(self.tokenizer.encode(o)) for o in outputs])
        
        return [(output, ResponseMetadata(prompt_tokens=total_prompt_tokens, completion_tokens=total_completion_tokens).__dict__) for output in outputs]


class Memory(Model):
    def __init__(
        self,
        *args: Any,
        **kwargs: Mapping[str, Any],
    ):
        super().__init__(*args, **kwargs)
        self.memory = None
        if self.model_name_or_path.find("memorag") != -1:
            self.memo_type = "beacon"
        else:
            self.memo_type = "longllm"

        if self.model_name_or_path.lower().find("chinese") != -1:
            self.prompts = zh_prompts
        else:
            self.prompts = en_prompts
        
        # internaly initialized
        context = kwargs['context'] if 'context' in kwargs else None
        self.memorize(context=context)

    def memorize(
        self, 
        context, 
        max_length=None,
        reload_model:bool=False
    ):
        context_inputs = self.template2ids([[
            {"role": "user", "content": self.prompts["context"].format(context=context)},
            {"role": "assistant", "content": "I have read the article. Please provide your question."}
        ]]).data

        # self.minference_patch()
        self.memory = DynamicCache()
        with torch.no_grad():
            model_outputs = self.model(**context_inputs, past_key_values=self.memory)
        self.memory = model_outputs.past_key_values
        self.context_inputs = context_inputs
        if reload_model:
            self.reload_model()

    def reset(
        self
    ) -> None:
        self.memory = None
        self.model.memory.reset()

    def answer(
        self,
        query, max_new_tokens=128) -> str:
        # return self.generate(self.prompts["qa"], query, max_new_tokens=max_new_tokens)[0]
        return self.generate(self.prompts["qa"], query, max_new_tokens=max_new_tokens)

    @ragoo.make
    def recall(
        self,
        query,
        max_new_tokens=128,
    ) -> str:
        start = time.monotonic()
        text_spans = self.generate(self.prompts["span"], query, max_new_tokens=max_new_tokens)
        print(f"----- Memory.recall() -----")
        print(f"batch size: {len(query)}")
        print(f"Memory.recall() took {time.monotonic() - start} seconds")
        return [[q, t] for q, t in zip(query, text_spans)]

    @ragoo.make
    def rewrite(
        self,
        query,
        max_new_tokens=128,
    ) -> str:
        start = time.monotonic()
        query = [d[0] for d in query]
        text_spans = [d[1] for d in query]
        surrogate_queries = self.generate(self.prompts["sur"], query, max_new_tokens=max_new_tokens)
        print(f"----- Memory.rewrite() -----")
        print(f"batch size: {len(query)}")
        print(f"Memory.rewrite() took {time.monotonic() - start} seconds")
        return [[q, t, s] for q, t, s in zip(query, text_spans, surrogate_queries)]

    def summarize(
        self, max_new_tokens:int=512) -> str:
        # return self.generate(self.prompts["sum"], max_new_tokens=max_new_tokens)[0]
        return self.generate(self.prompts["sum"], max_new_tokens=max_new_tokens)

    def format_prompt(self, inst: str, query: Union[str, List[str]]):
        if isinstance(query, str):
            return [[{"role": "user", "content": inst.format(question=query)}]]
        elif isinstance(query, list):
            return [[{"role": "user", "content": inst.format(question=q)}] for q in query]

    def generate(
        self, 
        instruct: Union[str, List[str]], 
        query: str = "",  
        max_new_tokens: int = 256,
        temperature: float = None,
        top_p: float = None,
        do_sample: bool = False,
        with_cache: bool = True
        # with_cache: bool = False
    ) -> List[str]:
        if not self.memory:
            raise ValueError("Memory is not initialized. Please ensure that memory has been formed before using generate.")

        if isinstance(instruct, str):
            instruct = [instruct]
    
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "temperature": temperature,
            "top_p": top_p
        }

        if self.memo_type == "longllm" and with_cache:
            generation_kwargs["past_key_values"] = copy.deepcopy(self.memory)
            past_kv = copy.deepcopy(self.memory)
            batch_size = len(query)
            past_kv.batch_repeat_interleave(batch_size)
            generation_kwargs["past_key_values"] = past_kv

        # outputs = []
        assert(len(instruct) == 1)
        for i, inst in enumerate(instruct):
            # if self.memo_type == "beacon":
            #     self.model.memory.reset(**self.memory)
            # self.format_prompt(inst, query)
            if query:
                prompt = self.format_prompt(inst, query)
                sample_inputs = self.template2ids(prompt)
            else:
                prompt = self.format_prompt(inst, query)
                sample_inputs = self.template2ids(prompt)
            
            if self.memo_type == "longllm" and with_cache:
                sample_inputs = self.merge_inputs(self.context_inputs, sample_inputs)
            
            response = self.ids2text(sample_inputs, **generation_kwargs)
            if self.memo_type == "longllm" and with_cache:
                del generation_kwargs["past_key_values"]
                torch.cuda.empty_cache()
        # return outputs
        return response
    
    def merge_inputs(self, inputs1: BatchEncoding, inputs2: BatchEncoding) -> BatchEncoding:
        i1 = inputs1['input_ids'].repeat(inputs2['input_ids'].size(0), 1)
        merged_input_ids = torch.cat((i1, inputs2['input_ids']), dim=1)
        # merged_input_ids = torch.cat([inputs1['input_ids'], inputs2['input_ids']], dim=1)
        i1 = inputs1['attention_mask'].repeat(inputs2['attention_mask'].size(0), 1)
        # merged_attention_mask = torch.cat([inputs1['attention_mask'], inputs2['attention_mask']], dim=1)
        merged_attention_mask = torch.cat([i1, inputs2['attention_mask']], dim=1)
        
        merged_inputs = BatchEncoding({
            'input_ids': merged_input_ids,
            'attention_mask': merged_attention_mask
        })
        return merged_inputs

    
    def save(self, path):
        if self.memo_type == "beacon":
            torch.save(self.memory, path)
        elif self.memo_type == "longllm":
            torch.save(
                {"memory": self.memory,
                 "context_inputs": self.context_inputs}, 
                 path)
        else:
            raise NotImplementedError
        
    def load(self, path):
        if self.memo_type == "beacon":
            self.memory = torch.load(path)
        elif self.memo_type == "longllm":
            _cache = torch.load(path)
            self.memory = _cache["memory"]
            self.context_inputs = _cache["context_inputs"]
        

class MemoRAG:
    def __init__(
        self, 
        mem_model_name_or_path: str, 
        ret_model_name_or_path: str,
        gen_model_name_or_path: str=None,
        mem_model_gpu_id: int=None,
        gen_model_gpu_id: int=None,
        customized_gen_model=None,
        ret_hit:int=3,
        retrieval_chunk_size:int=512,
        cache_dir:Optional[str]=None,
        access_token:Optional[str]=None,
        beacon_ratio:int=4,
        load_in_4bit:bool=False,
        enable_flash_attn: bool=True,
        context=None,
    ):

        if mem_model_name_or_path.lower().find("chinese") != -1:
            self.prompts = zh_prompts
            retrieval_chunk_size = 2048
        else:
            self.prompts = en_prompts
            
        self.augmenter = MemoAugmenter()

        self.mem_model = Memory(
            mem_model_name_or_path,
            cache_dir=cache_dir,
            beacon_ratio=beacon_ratio,
            load_in_4bit=load_in_4bit,
            enable_flash_attn=enable_flash_attn,
            device=mem_model_gpu_id)

        if gen_model_name_or_path:
            self.gen_model = Model(
                gen_model_name_or_path,
                cache_dir=cache_dir,
                access_token=access_token,
                load_in_4bit=load_in_4bit,
                enable_flash_attn=enable_flash_attn,
                device=gen_model_gpu_id)      
        elif customized_gen_model:  # for API-based models
            self.gen_model = customized_gen_model
        else:
            self.gen_model = self.mem_model    

        self.retriever = DenseRetrieverWrapper(
            ret_model_name_or_path, hits=ret_hit, cache_dir=cache_dir, load_in_4bit=load_in_4bit, context=context
        )
        
            
    def __call__(
        self, 
        query: Union[str, List[str]] = None, 
        task_type: str = "memorag", 
        max_new_tokens: int = 256,
        # reset_each_call: bool = False,
        use_memory_answer: bool = False
    ):
        # assert self.gen_model is not None
        
        # if reset_each_call:
        #     self.mem_model.reset()
        #     self.retriever.cleanup()

        # if not self.mem_model.memory:
        #     if not context:
        #         raise ValueError("Please provide your input context...")
        #     self.memorize(context)

        if task_type == 'memorag':
            return self._handle_rag(query, max_new_tokens, use_memory_answer)
        else:
            raise NotImplementedError(f"Task type '{task_type}' is not supported.")
        
    def _handle_rag(self, query: Union[str, List[str]], max_new_tokens: int, use_memory_answer: bool):
        text_spans = self.mem_model.recall(query)   # return [query, text_span]

        surrogate_queries = self.mem_model.rewrite(text_spans)  # return [query, text_span, surrogate_query]
        
        retrieval_query = self.augmenter.prepare_retrieval_query(surrogate_queries) # return [query, retrieval_queries]
        
        topk = self.retriever.search(queries=retrieval_query) # return queries, scores_list, indices_list
        
        prompts = self.retriever.format_retrieved_results(topk) # return [query, knowledge]
        
        output = self.gen_model.generate(prompts, max_new_tokens=max_new_tokens)
        
        # result = self._generate_response("qa_gen", knowledge, max_new_tokens)
        return output

    # @ragoo.make
    # def _prepare_retrieval_query(self, query, text_spans, surrogate_queries):
    #     retrieval_queries = []
    #     for text_span, surrogate_query in zip(text_spans, surrogate_queries):
    #         retrieval_query = text_span.split("\n") + surrogate_query.split("\n")
    #         retrieval_query = [q for q in retrieval_query if len(q.split()) > 3]
    #         retrieval_queries.append(retrieval_query)
    #     potential_answers = None
    #     # if use_memory_answer:
    #     #     print("Using memory answer...")
    #     #     potential_answers = self.mem_model.answer(query)
    #     #     for i, retrieval_query in enumerate(retrieval_queries):
    #     #         retrieval_queries[i].append(potential_answers[i])
    #     for i, retrieval_query in enumerate(retrieval_queries):
    #         retrieval_queries[i].append(query[i])
    #     return retrieval_queries, potential_answers

    # def _retrieve(self, retrieval_query):
    #     results = []
    #     topk_scores_list, topk_indices_list = self.retriever.search(queries=retrieval_query).get()
    #     for topk_scores, topk_indices in zip(topk_scores_list, topk_indices_list):
    #         topk_indices = list(chain(*[topk_index.tolist() for topk_index in topk_indices]))
    #         topk_indices = sorted(set([x for x in topk_indices if x > -1]))
    #         results.append([self.retrieval_corpus[i].strip() for i in topk_indices])
    #     # return [self.retrieval_corpus[i].strip() for i in topk_indices]
    #     return results

    # def _generate_response(self, task_key: str, knowledge: str, max_new_tokens: int):
    #     # get return [query, knowledge]
    #     query = [d[0] for d in knowledge]
    #     knowledge = [d[1] for d in knowledge]
    #     prompts = []
    #     for q, k in zip(query, knowledge):
    #         prompt = self.prompts[task_key].format(input=q, context=k) if q else self.prompts[task_key].format(context=k)
    #         prompts.append(prompt)
        
    #         # `longllm` stores/restores memory by past_key_values, user can control it by `with_cache`
    #     # output = self.gen_model.generate(prompts, max_new_tokens=max_new_tokens, with_cache=False)
    #     output = self.gen_model.generate(prompts, max_new_tokens=max_new_tokens)

    #     torch.cuda.empty_cache() 
    #     return output