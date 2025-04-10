import sys
import os

workspace_dir = os.environ["WORKSPACE_DIR"]
sys.path.append(workspace_dir)

import ragoo
from algorithms.ircot.ircot import IRCoT
from data.dataloader import load_c4_articles

length = 1000
ircot = IRCoT(k=6, path=os.path.join(workspace_dir, "tests", "ircot"))
ircot.add_docs(
    documents=load_c4_articles(
        "/home/luis/c4/realnewslike",
        max_articles=1000,
        processing=lambda s: s[:length] if len(s) > length else s,
    )
)
result = ircot.ragoo_call(
    query="Which Stanford professor studies the neuroscience of Alzheimer's?",
    request_id=0,
    steps=1
)

if __name__ == "__main__":
    rag_calling = ragoo.get_rag(result)
    print(rag_calling)

    import orchestration.orchestrator as orchestrator

    # workspace_dir = os.environ["WORKSPACE_DIR"]
    # server_script = f""". ~/miniconda3/etc/profile.d/conda.sh && conda activate ragoo && export WORKSPACE_DIR={os.environ['WORKSPACE_DIR']}"""
    # orchestrator.run(
    #     rag_calling,
    #     config_path=workspace_dir + "/tests/ircot/config.json",
    #     server_script=server_script,
    # )
