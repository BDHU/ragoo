import sys, os, time
import torch

sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo

from algorithms.memorag.memorag import MemoRAG

from transformers.utils import logging as hf_logging
hf_logging.disable_progress_bar()

def run():
    test_txt = open("harry_potter.txt").read()
    pipe = MemoRAG(
        # mem_model_name_or_path="TommyChien/memorag-mistral-7b-inst",
        # mem_model_name_or_path="TommyChien/memorag-qwen2-7b-inst",
        mem_model_name_or_path="Qwen/Qwen2.5-7B-Instruct",
        ret_model_name_or_path="BAAI/bge-m3",
        gen_model_name_or_path="Qwen/Qwen2.5-7B-Instruct",
        mem_model_gpu_id=0,
        gen_model_gpu_id=1,
        context=test_txt,
    )
    
    query = ["how many times does the chamber be opened in Harry Potter?", "Who is the author of Harry Potter?"]
    with torch.no_grad():
        res = pipe(query=query, task_type="memorag", max_new_tokens=256)
    return res


if __name__ == "__main__":
    result = run()
    print("--------- Results ---------")
    print(f"Using MemoRAG to produce the answer: \n{result}")
    rag_calling = ragoo.get_rag(result)
    
    import orchestration.orchestrator as orchestrator
    workspace_dir = os.environ["WORKSPACE_DIR"]
    server_script = f""". ~/miniconda3/etc/profile.d/conda.sh && conda activate ~/workspace/.conda_fluid && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']}"""
    orchestrator.run(
        rag_calling,
        config_path=workspace_dir + "/tests/memorag/config.json",
        server_script=server_script,
        do_optimization=True,
    )