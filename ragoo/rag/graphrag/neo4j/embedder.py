from typing import Any, Dict
from dataclasses import dataclass

import torch
from transformers import AutoModel, AutoTokenizer

@dataclass
class Neo4jEmbedderConfig:
    model_id: str
    backend: str

def init_neo4j_embedder(embedder_config: Neo4jEmbedderConfig) -> Any:
    backend = embedder_config.backend
    if backend == "hf":
        return HFNeo4jEmbedder(embedder_config.model_id)
    else:
        raise NotImplementedError(f"Embedder backend {backend} not implemented, support 'hf' only")

def pooling(outputs: torch.Tensor, inputs: Dict,  strategy: str = 'cls') -> torch.Tensor:
    if strategy == 'cls':
        outputs = outputs[:, 0]
        # outputs = outputs
    elif strategy == 'mean':
        outputs = torch.sum(
            outputs * inputs["attention_mask"][:, :, None], dim=1) / torch.sum(inputs["attention_mask"], dim=1, keepdim=True)
    else:
        raise NotImplementedError
    return outputs.detach().cpu().numpy()

class HFNeo4jEmbedder():
    def __init__(
        self,
        model_id: str,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id, device_map="cuda")
        
    def __call__(self, *args, **kwargs):
        self.embed(*args, **kwargs)

    @torch.inference_mode
    def embed(self, text: str | list[str]):
        inputs = self.tokenizer(text, padding=True, return_tensors="pt")
        for k, v in inputs.items():
            inputs[k] = v.cuda()
        outputs =self.model(**inputs).last_hidden_state
        embeddings = pooling(outputs, inputs, "cls")
        return embeddings