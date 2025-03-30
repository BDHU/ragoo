import re
import sys
import os


sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from algorithms.hipporag.hipporag import HippoRAGAlgorithm
from tests.hipporag.utils import passages


def run(query):
    return HippoRAGAlgorithm(passages, 0.75)(query=query)


if __name__ == "__main__":
    result = run("Which Stanford professor studies the neuroscience of Alzheimer's?")
    rag_calling = ragoo.get_rag(result)
    print(rag_calling)

    # HippoRAGRetriever address in JSON must always be localhost.
    import orchestration.orchestrator as orchestrator

    workspace_dir = os.environ["WORKSPACE_DIR"]
    server_script = f""". ~/miniconda/etc/profile.d/conda.sh && conda activate ragoo && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']} && export GOOGLE_KEY={os.environ['GOOGLE_KEY']}"""
    orchestrator.run(
        rag_calling,
        config_path=workspace_dir + "/tests/hipporag/config.json",
        server_script=server_script,
    )
