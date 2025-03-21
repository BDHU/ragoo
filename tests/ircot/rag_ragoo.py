import re
import sys
import os


sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from algorithms.ircot.ircot import IRCoT
from baseline import passages

ircot = IRCoT()


def run(query):
    ircot.add_docs(documents=passages)
    return ircot(query=query, steps=1)


if __name__ == "__main__":
    result = run("Which Stanford professor studies the neuroscience of Alzheimer's?")
    rag_calling = ragoo.get_rag(result)
    print(rag_calling)

    import orchestration.orchestrator as orchestrator

    workspace_dir = os.environ["WORKSPACE_DIR"]
    server_script = f""". ~/miniconda/etc/profile.d/conda.sh && conda activate ragoo && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']} && export GOOGLE_KEY={os.environ['GOOGLE_KEY']}"""
    orchestrator.run(
        rag_calling,
        config_path=workspace_dir + "/tests/ircot/config.json",
        server_script=server_script,
    )
