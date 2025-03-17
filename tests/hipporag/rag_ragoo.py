import re
import sys
import os


sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from algorithms.hipporag import HippoRAGAlgorithm


def run(query):
    docs = [
        re.sub(r"[^a-zA-Z0-9 ']", "", passage)
        for passage in [
            "Professor Thomas at Stanford University is a neuroscientist studying Alzheimer's disease.",
            "Alzheimer's disease is a neurodegenerative condition affecting millions worldwide.",
            "The World Cup is a global soccer competition held every four years.",
            "The 2026 World Cup will be hosted by the United States, Canada, and Mexico.",
            "Stanford University is located in California.",
            "California is a state in the United States known for its notable stadiums, such as Los Angeles Stadium.",
            "Los Angeles Stadium will host the FIFA World Cup 2026 fixtures, including five group stage matches, two Round of 32 ties, and a quarter-final.",
        ]
    ]

    hrag = HippoRAGAlgorithm(docs)
    hrag.index()

    result = hrag(query=query)
    return result


if __name__ == "__main__":
    result = run("Which Stanford professor studies the neuroscience of Alzheimer's?")
    rag_calling = ragoo.get_rag(result)
    print(rag_calling)

    import orchestration.orchestrator as orchestrator
    workspace_dir = os.environ["WORKSPACE_DIR"]
    server_script = f"""source ~/miniconda3/etc/profile.d/conda.sh && conda activate ~/workspace/.conda_fluid && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']} && export GOOGLE_KEY={os.environ['GOOGLE_KEY']}"""
    orchestrator.run(
        rag_calling,
        config_path=workspace_dir + "/tests/hipporag/config.json",
        server_script=server_script,
    )
