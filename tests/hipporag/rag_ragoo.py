import re
import sys
import os
import shutil


sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from algorithms.hipporag.hipporag import HippoRAGAlgorithm
from data.dataloader import load_c4_articles

target_directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
if os.path.exists(target_directory) and os.path.isdir(target_directory):
    shutil.rmtree(target_directory)
    print(f"Deleted directory: {target_directory}")

length = 1000
hr = HippoRAGAlgorithm(
    docs=load_c4_articles(
        "/home/luis/c4/realnewslike",
        max_articles=100,
        processing=lambda s: re.sub(r"[^a-zA-Z0-9 '-,.]", "", s)[:length],
    ),
    similarity_threshold=0.8,
)
result = hr(query="Which Stanford professor studies the neuroscience of Alzheimer's?")

if __name__ == "__main__":
    rag_calling = ragoo.get_rag(result)
    print(rag_calling)

    # HippoRAGRetriever address in JSON must always be localhost.
    import orchestration.orchestrator as orchestrator

    workspace_dir = os.environ["WORKSPACE_DIR"]
    server_script = f""". ~/miniconda3/etc/profile.d/conda.sh && conda activate ragoo && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']} && export GOOGLE_KEY={os.environ['GOOGLE_KEY']}"""
    orchestrator.run(
        rag_calling,
        config_path=workspace_dir + "/tests/hipporag/config.json",
        server_script=server_script,
    )
