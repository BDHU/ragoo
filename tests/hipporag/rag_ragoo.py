import sys
import os


sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from algorithms.hipporag.baseline.hipporag import HippoRAG, HippoRAGWrapper

hr = HippoRAGWrapper()
result = hr.ragoo_call(
    query="Which Stanford professor studies the neuroscience of Alzheimer's?"
)

if __name__ == "__main__":
    rag_calling = ragoo.get_rag(result)
    print(rag_calling)

    import orchestration.orchestrator as orchestrator

    workspace_dir = os.environ["WORKSPACE_DIR"]
    server_script = f""". ~/miniconda3/etc/profile.d/conda.sh && conda activate ~/workspace/.conda_fluid && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']} && export GOOGLE_KEY={os.environ['GOOGLE_KEY']}"""
    orchestrator.run(
        rag_calling,
        config_path=workspace_dir + "/tests/hipporag/config.json",
        server_script=server_script,
    )
