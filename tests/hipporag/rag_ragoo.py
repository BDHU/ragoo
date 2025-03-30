import re
import sys
import os


sys.path.append(os.environ["WORKSPACE_DIR"])

import ragoo
from algorithms.hipporag.hipporag import HippoRAGAlgorithm
from data.dataloader import load_c4_articles

length = 1000
hr = HippoRAGAlgorithm(
    documents=load_c4_articles(
        "/home/luis/c4/realnewslike",
        max_articles=1000,
        processing=lambda s, length: re.sub(r"[^a-zA-Z0-9 '-,.]", "", s[:length] if len(s) > length else s),
    ),
    similarity_threshold=0.75,
)
result = hr(query="Which Stanford professor studies the neuroscience of Alzheimer's?")

if __name__ == "__main__":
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
