import json
import os
import pickle
from collections import defaultdict
import time
import re
import sys
import igraph as ig
import numpy as np
import pandas as pd
from vllm import RequestOutput, SamplingParams

curr_dir = os.path.dirname(os.path.abspath(__file__))
workspace_dir = os.environ["WORKSPACE_DIR"]
sys.path.append(workspace_dir)

import ragoo
from ragoo import Augmenter, VLLM
from ragoo.utils import ResponseMetadata

from algorithms.hipporag.baseline.contriever import ContrieverEmbedder
from algorithms.hipporag.baseline import prompts


class HippoRAGAugmenter(Augmenter):
    def __init__(self):
        super().__init__()
        self.generation_instruction = prompts.generation_instruction
        self.entity_extraction_instruction = prompts.entity_extraction_instruction

    @ragoo.make
    def generate_entity_extraction_prompt(self, batch):
        results = []
        for entry in batch:
            # query = entry.get("args", [])[0]
            query = entry
            prompt = (
                self.entity_extraction_instruction
                + prompts.query_prompt_template.format(query)
            )
            results.append(prompt)
        return results

    @ragoo.make
    def process_entity_extraction_response(self, batch):
        start = time.monotonic()
        def extract_json_dict(text):
            pattern = r"\{(?:[^{}]|(?:\{(?:[^{}]|(?:\{[^{}]*\})*)*\})*)*\}"
            match = re.search(pattern, text)
            if match:
                json_string = match.group()
                try:
                    json_dict = json.loads(json_string)
                    return json_dict
                except json.JSONDecodeError:
                    return ""
            else:
                return ""

        results = []
        for entry in batch:
            text = entry
            # text = entry.get("args", [])[0]
            # if isinstance(text, RequestOutput):
            #     # print(f"Text: {text}")
            #     text = text.outputs[0].text
            json_dict = extract_json_dict(text)
            if json_dict is None or json_dict == "":
                named_entities = []
            else:
                named_entities = json_dict.get("named_entities", [])
            results.append(named_entities)
        return results

    @ragoo.make
    def generate_prompt(self, batch, query):
        results = []
        assert(len(batch) == len(query))
        for entry, q in zip(batch, query):
            # passages = entry.get("args", [])[0]
            passages = entry
            # query = entry.get("args", [])[1]
            user_prompt = ""
            for passage in passages:
                user_prompt += f"Wikipedia Title: {passage}\n\n"
            user_prompt += "Question: " + str(q) + "\nThought: "
            full_prompt = f"{self.generation_instruction}\n\n{user_prompt}"
            results.append(full_prompt)

        return results


class HippoRAGGenerator(VLLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @ragoo.make
    def extract_entities(self, prompts):
        sampling_params = SamplingParams(
            temperature=0.0,
            min_tokens=1,
            max_tokens=300,
            stop=["\n\n"],
        )
        results = super().generate(prompts, sampling_params=sampling_params).get()
        results = [r.outputs[0].text for r in results]
        return results
    
    @ragoo.make
    def generate(
        self,
        *args,
        **kwargs,
    ):
        """
        Generate text from the vLLM model. All params forwarded to vllm.LLM.generate.
        """
        sampling_params = SamplingParams(
            temperature=0.0,
            min_tokens=1,
        )
        output = self.llm.generate(*args, sampling_params, use_tqdm=False, **kwargs)
        if isinstance(output, RequestOutput):
            completion_text = output.outputs[0].text
            total_completion_tokens = len(output.outputs[0].token_ids)
            total_prompt_tokens = len(output.prompt_token_ids)
            return [(completion_text, ResponseMetadata(prompt_tokens=total_prompt_tokens, completion_tokens=total_completion_tokens).__dict__)]
        
        total_prompt_tokens = 0
        total_completion_tokens = 0
        completions = []
        for response in output:
            completions.append(response.outputs[0].text)
            total_completion_tokens += len(response.outputs[0].token_ids)
            total_prompt_tokens += len(response.prompt_token_ids)
        return [(c, ResponseMetadata(prompt_tokens=total_prompt_tokens, completion_tokens=total_completion_tokens).__dict__) for c in completions]


class HippoRAGWrapper:
    def __init__(
        self,
    ):
        self.reranker = HippoRAG()
        self.augmenter = HippoRAGAugmenter()
        self.generator = HippoRAGGenerator(model="meta-llama/Meta-Llama-3-8B-Instruct", enforce_eager=True)
        
        
    def __call__(self, query: str):
        prompts = self.augmenter.generate_entity_extraction_prompt([{"args": [query]}])
        query_ner_list = self.generator.extract_entities(prompts).get()
        processed_ner_list = self.augmenter.process_entity_extraction_response(
            [{"args": [query_ner_list[0]]}]
        ).get()
        retrieved_passages = self.reranker.rank_docs([{"args": processed_ner_list}]).get()
        prompt = self.augmenter.generate_prompt(
            [{"args": [retrieved_passages, query]}]
        ).get()
        response = self.generator.generate(prompt).get()[0]
        if isinstance(response, RequestOutput):
            response = response.outputs[0].text
        return response
    
    def ragoo_call(self, query):
        prompts = self.augmenter.generate_entity_extraction_prompt(query)
        query_ner_list = self.generator.extract_entities(prompts)
        processed_ner_list = self.augmenter.process_entity_extraction_response(
            query_ner_list
        )
        retrieved_passages = self.reranker.rank_docs(processed_ner_list)
        prompt = self.augmenter.generate_prompt(retrieved_passages, query)
        response = self.generator.generate(prompt)
        return response
        
        


class HippoRAG:
    def __init__(
        self,
    ):
        self.embed_model = ContrieverEmbedder("facebook/contriever")
        self._load_corpus()
        self._load_graph_components()
        self._build_igraph()

        self.kb_node_phrase_embeddings = self.embed_model.encode_text(
            self.phrases.tolist()
        )

        # self.augmenter = HippoRAGAugmenter()
        # self.generator = HippoRAGGenerator(model="meta-llama/Meta-Llama-3-8B-Instruct", enforce_eager=True)

    def get_class_path(self):
        return os.path.join(curr_dir, "hipporag")

    def get_init_params(self):
        return {
            "args": [],
            "kwargs": {},
        }

    def _load_pickle(self, filename):
        with open(os.path.join(curr_dir, "graph", filename), "rb") as f:
            return pickle.load(f)

    def _load_corpus(self):
        with open(
            os.path.join(
                curr_dir,
                "graph",
                "openie_ragoo_results_ner_gpt-3.5-turbo-1106_32.json",
            ),
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        self.extracted_triples = data["docs"]
        self.dataset_df = pd.DataFrame(
            {"paragraph": [doc["passage"] for doc in self.extracted_triples]}
        )

    def _load_graph_components(self):
        self.docs_to_facts_mat = self._load_pickle(
            "ragoo_facts_and_sim_graph_doc_to_facts_csr_ents_only_lower_preprocess_ner.v3.subset.p"
        )  # (num_docs, num_facts) CSR
        self.facts_to_phrases_mat = self._load_pickle(
            f"ragoo_facts_and_sim_graph_facts_to_phrases_csr_ents_only_lower_preprocess_ner.v3.subset.p"
        )  # (num_facts, num_phrases)

        self.doc_to_phrases_mat = self.docs_to_facts_mat.dot(self.facts_to_phrases_mat)
        self.doc_to_phrases_mat[self.doc_to_phrases_mat.nonzero()] = 1
        self.phrase_to_num_doc = self.doc_to_phrases_mat.sum(axis=0).T

        phrase_dict = self._load_pickle(
            f"ragoo_facts_and_sim_graph_phrase_dict_ents_only_lower_preprocess_ner.v3.subset.p"
        )  # phrase_dict is {phrase_str: phrase_idx}
        sorted_phrases = sorted(
            phrase_dict.items(), key=lambda kv: kv[1]
        )  # Sort by index
        self.phrases = np.array(
            [p[0] for p in sorted_phrases]
        )  # shape = (num_phrases,)
        graph_file = f"ragoo_facts_and_sim_graph_mean_0.8_thresh_ents_only_lower_preprocess_ner_facebook_contriever.v3.subset.p"
        with open(
            os.path.join(
                curr_dir,
                "graph",
                graph_file,
            ),
            "rb",
        ) as f:
            self.graph_plus = pickle.load(f)

        self._build_adjacency()

    def _build_adjacency(self):
        self.kg_adj_list = defaultdict(dict)
        self.kg_inverse_adj_list = defaultdict(dict)
        self.edges_set = set()

        for (p1, p2), w in self.graph_plus.items():
            if (
                p1 != p2
                and (p1, p2) not in self.edges_set
                and (p2, p1) not in self.edges_set
            ):
                self.edges_set.add((p1, p2))
                self.kg_adj_list[p1][p2] = w
                self.kg_inverse_adj_list[p2][p1] = w

    def _build_igraph(self):
        self.g = ig.Graph(len(self.phrases), list(self.edges_set), directed=False)
        self.g.es["weight"] = [self.graph_plus[(u, v)] for (u, v) in self.edges_set]

    def get_passage_by_idx(self, idx: int):
        """Return the paragraph text for a given doc index."""
        if 0 <= idx < len(self.dataset_df):
            return self.dataset_df.iloc[idx]["paragraph"]
        return ""

    @ragoo.make
    def rank_docs(self, batch):
        """
        Given a user query, find top_k relevant docs. Done by performing NER on the query, linking to the best phrase(s), and running PPR.
        """

        start = time.monotonic()
        def min_max_normalize(vector: np.ndarray):
            mn, mx = vector.min(), vector.max()
            return (vector - mn) / (mx - mn) if mx - mn >= 1e-12 else vector

        results = []
        top_k = 5
        for entry in batch:
            # query_ner_list = entry.get("args", [])[0]
            query_ner_list = entry
            if len(query_ner_list) > 0:
                all_phrase_weights = self.link_node_by_dpr(query_ner_list)
                ppr_phrase_probs = self.run_personalized_pagerank(all_phrase_weights)
                fact_prob = self.facts_to_phrases_mat.dot(ppr_phrase_probs)
                doc_prob = min_max_normalize(self.docs_to_facts_mat.dot(fact_prob))
            else:
                doc_prob = np.ones(len(self.dataset_df)) / len(
                    self.dataset_df
                )  # Uniform distribution
            sorted_doc_ids = np.argsort(doc_prob)[::-1]
            ranks = sorted_doc_ids[:top_k].tolist()
            retrieved_passages = [self.get_passage_by_idx(r) for r in ranks]
            results.append(retrieved_passages)
        return results

    def link_node_by_dpr(self, query_ner_list: list):
        """
        For each NER phrase, embed it, compare with all node embeddings, pick the highest-sim node.
        """
        qner_embs = self.embed_model.encode_text(query_ner_list)
        sim_matrix = np.dot(qner_embs, self.kb_node_phrase_embeddings.T)

        all_phrase_weights = np.zeros(len(self.phrases))

        for i in range(len(query_ner_list)):
            row = sim_matrix[i]
            best_idx = np.argmax(row)

            doc_freq = self.phrase_to_num_doc[best_idx]
            weight = 1.0 / doc_freq if doc_freq > 0 else 1.0

            all_phrase_weights[best_idx] = max(all_phrase_weights[best_idx], weight)

        return all_phrase_weights

    def run_personalized_pagerank(self, reset_vector: np.ndarray):
        reset_vector_list = reset_vector.tolist()
        ppr = self.g.personalized_pagerank(
            damping=0.5,
            reset=reset_vector_list,
            weights="weight",
            directed=False,
            implementation="prpack",
        )
        return np.array(ppr)

    def __call__(self, query: str):
        prompts = self.augmenter.generate_entity_extraction_prompt([{"args": [query]}])
        query_ner_list = self.generator.extract_entities(prompts).get()
        processed_ner_list = self.augmenter.process_entity_extraction_response(
            [{"args": [query_ner_list[0]]}]
        ).get()
        retrieved_passages = self.rank_docs([{"args": processed_ner_list}]).get()
        prompt = self.augmenter.generate_prompt(
            [{"args": [retrieved_passages, query]}]
        ).get()
        response = self.generator.generate(prompt).get()[0]
        if isinstance(response, RequestOutput):
            response = response.outputs[0].text
        return response

    def ragoo_call(self, query):
        prompts = self.augmenter.generate_entity_extraction_prompt(query)
        query_ner_list = self.generator.extract_entities(prompts)
        processed_ner_list = self.augmenter.process_entity_extraction_response(
            query_ner_list
        )
        retrieved_passages = self.rank_docs(processed_ner_list)
        prompt = self.augmenter.generate_prompt(retrieved_passages, query)
        response = self.generator.generate(prompt)
        return response
